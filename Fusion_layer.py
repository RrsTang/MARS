from Discriminator import Discriminator, GradientReversalFn
import torch
from torch import nn
import torch.optim as optim
from transformer_tokenizer import *
from tools import *
import re
import pickle
from contrastive_layer import *

class FusionLayer(nn.Module):
    def __init__(self, config, embedding_size):
        super().__init__()
        self.embedding_size = embedding_size
        self.use_fuse = config['use_fuse']
        self.use_Discriminator = config['use_Discriminator']
        self.dataset_name = config['dataset_name']
        self.id2sentence_embedding_init()
        if self.use_fuse:
            if config['warmup']:
                self.begin = False
                self.begin_count = 0
            else:
                self.begin = True
            self.lr = config['learning_rate']
            self.contrastive_layer_user = ContrastiveLearner(self.sentence_emb_dim, self.embedding_size, config['temp'])
            self.contrastive_layer_item = ContrastiveLearner(self.sentence_emb_dim, self.embedding_size, config['temp'])


            self.enhancer_user = Enhancer(self.embedding_size, self.embedding_size)
            self.enhancer_item = Enhancer(self.embedding_size, self.embedding_size)

            self.Discriminator_user = Discriminator(self.embedding_size)
            self.Discriminator_item = Discriminator(self.embedding_size)

            self.optimizer_D_user = optim.AdamW(self.Discriminator_user.parameters(), lr=self.lr)
            self.optimizer_D_item = optim.AdamW(self.Discriminator_item.parameters(), lr=self.lr)

            self.loss = nn.BCEWithLogitsLoss()
            self.lambda_div = config['lambda_div']
            

    def id2sentence_embedding_init(self, config=None):
        if config is None:
            id_token_map_path = f"id_token_map/{self.dataset_name}"
            if self.dataset_name == 'ml-1m-auged-cold' or self.dataset_name == 'ml-1m-auged':
                self.config = {
                    'user_sentences_file': 'data/ml-1m/aug/user_sentences.txt',
                    'item_sentences_file': 'data/ml-1m/aug/item_sentences.txt',
                    'user_pattern': re.compile(r'User ID is (\w+)'),
                    'item_pattern': re.compile(r'Movie ID is (\w+)'),
                    'save_path': 'data/ml-1m/aug/sentence_embedding',
                    'sentence_emb_dim': 1024,
                    'id2token_file': f'{id_token_map_path}/id2token.pkl',
                    'token2id_file': f'{id_token_map_path}/token2id.pkl'
                }
            elif self.dataset_name == 'amazon-baby':
                self.config = {
                    'user_sentences_file': 'data/amazon-baby/aug/user_sentences.txt',
                    'item_sentences_file': 'data/amazon-baby/aug/item_sentences.txt',
                    'user_pattern': re.compile(r'User ID is (\w+)'),
                    'item_pattern': re.compile(r'Item ID is (\w+)'),
                    'save_path': 'data/amazon-baby/aug/sentence_embedding',
                    'sentence_emb_dim': 1024,
                    'id2token_file': f'{id_token_map_path}/id2token.pkl',
                    'token2id_file': f'{id_token_map_path}/token2id.pkl'
                }
            else:
                raise ValueError(f"Dataset name {self.dataset_name} not supported")
        else:
            self.config = config
        self.sentence_emb_dim = self.config['sentence_emb_dim']
        self.user_sentences_file = self.config['user_sentences_file']
        self.item_sentences_file = self.config['item_sentences_file']
        self.user_pattern = self.config['user_pattern']
        self.item_pattern = self.config['item_pattern']
        self.save_path = self.config['save_path']
        with open(self.config['id2token_file'], "rb") as f:
            self.id2token = pickle.load(f)
        with open(self.config['token2id_file'], "rb") as f:
            self.token2id = pickle.load(f)
        self.user_id2sentence_embedding, self.item_id2sentence_embedding = text2embedding_one2one(self.user_sentences_file, 
                                                                                                self.item_sentences_file, 
                                                                                                self.user_pattern, 
                                                                                                self.item_pattern, 
                                                                                                self.save_path,
                                                                                                self.token2id)

    def calculate_loss(self):
        loss_contrastive = self.calculate_contrastive_loss()
        if not self.use_Discriminator:
            return loss_contrastive
        loss_G = self.calculate_G_loss()
        return loss_G + loss_contrastive

    def calculate_contrastive_loss(self):
        loss_user = self.contrastive_layer_user.calculate_loss()
        loss_item = self.contrastive_layer_item.calculate_loss()
        loss = loss_user + loss_item
        return loss
        
    def calculate_G_loss(self):
        self.Discriminator_user.eval_mode()
        self.Discriminator_item.eval_mode()
        pred_fused_user = self.Discriminator_user(self.fused_user_embeddings)
        pred_fused_item = self.Discriminator_item(self.fused_item_embeddings)

        loss_G_user = self.loss(pred_fused_user, torch.zeros_like(pred_fused_user))
        loss_G_item = self.loss(pred_fused_item, torch.zeros_like(pred_fused_item))

        def diversity_penalty(embeddings, lambda_div):
            embeddings = torch.mean(embeddings, dim=1)
            normalized_emb = F.normalize(embeddings, p=2, dim=1)
            cos_sim = torch.mm(normalized_emb, normalized_emb.t())
            batch_size = cos_sim.size(0)
            triu_indices = torch.triu_indices(batch_size, batch_size, offset=1)
            upper_tri = cos_sim[triu_indices[0], triu_indices[1]]
            return torch.mean(upper_tri) * lambda_div

        div_user = diversity_penalty(self.fused_user_embeddings, self.lambda_div)
        div_item = diversity_penalty(self.fused_item_embeddings, self.lambda_div)

        loss_G = loss_G_user + loss_G_item + div_user + div_item
        self.Discriminator_user.train_mode()
        self.Discriminator_item.train_mode()
        return loss_G
        
    def calculate_D_loss(self):
        pred_feature_user = self.Discriminator_user(self.user_feature_embeddings)
        pred_feature_item = self.Discriminator_item(self.item_feature_embeddings)
        pred_fused_user = self.Discriminator_user(self.fused_user_embeddings.detach())
        pred_fused_item = self.Discriminator_item(self.fused_item_embeddings.detach())
        loss_D_user = self.loss(pred_feature_user, torch.zeros_like(pred_feature_user)) + self.loss(pred_fused_user, torch.ones_like(pred_fused_user))
        loss_D_item = self.loss(pred_feature_item, torch.zeros_like(pred_feature_item)) + self.loss(pred_fused_item, torch.ones_like(pred_fused_item))
        loss_D = loss_D_user + loss_D_item

        return loss_D

    def W_loss(self, real_scores, fake_scores):
        return - torch.mean(real_scores) + torch.mean(fake_scores)

    def compute_gradient_penalty(self, D, real_samples, fake_samples, device, lambda_=10.0):
        batch_size = real_samples.size(0)
        feature_num = real_samples.size(1)
        emb_size = real_samples.size(2)
        alpha = torch.rand(batch_size, 1, 1, device=device)
        interpolates = alpha * real_samples + (1 - alpha) * fake_samples
        interpolates = interpolates.clone().detach().requires_grad_(True)
        d_interpolates = D(interpolates)
        grad_outputs = torch.ones_like(d_interpolates, device=device)
        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=grad_outputs,
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]

        gradients = gradients.view(batch_size, -1)
        gradient_norm = gradients.norm(2, dim=1)
        gradient_penalty = lambda_ * ((gradient_norm - 1) ** 2).mean()

        return gradient_penalty

    def forward(self, user_sparse_embedding, user_dense_embedding, item_sparse_embedding, item_dense_embedding, interaction):
        if user_dense_embedding is None:
            self.user_feature_embeddings = user_sparse_embedding
        else:
            self.user_feature_embeddings = torch.concat([user_sparse_embedding, user_dense_embedding], dim=1)
        if item_dense_embedding is None:
            self.item_feature_embeddings = item_sparse_embedding
        else:
            self.item_feature_embeddings = torch.concat([item_sparse_embedding, item_dense_embedding], dim=1)

        if not self.begin:
            return torch.concat([self.user_feature_embeddings, self.item_feature_embeddings], dim=1)

        user_ids = interaction['user_id']
        item_ids = interaction['item_id']
        
        self.user_sentence_embeddings = self.user_id2sentence_embedding[user_ids]
        self.item_sentence_embeddings = self.item_id2sentence_embedding[item_ids]

        user_sentence_embeddings_cont1, user_feature_embeddings_cont1 = self.contrastive_layer_user(self.user_sentence_embeddings, self.user_feature_embeddings)
        item_sentence_embeddings_cont1, item_feature_embeddings_cont1 = self.contrastive_layer_item(self.item_sentence_embeddings, self.item_feature_embeddings)
        
        fused_user_embeddings = self.enhancer_user(user_sentence_embeddings_cont1, user_feature_embeddings_cont1)
        fused_item_embeddings = self.enhancer_item(item_sentence_embeddings_cont1, item_feature_embeddings_cont1)

        self.fused_user_embeddings = fused_user_embeddings + self.user_feature_embeddings
        self.fused_item_embeddings = fused_item_embeddings + self.item_feature_embeddings
        all_embeddings = torch.concat([self.fused_user_embeddings, self.fused_item_embeddings], dim=1)
        return all_embeddings

