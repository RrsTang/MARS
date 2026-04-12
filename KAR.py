import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from transformer_tokenizer import *
from tools import *
import re
import pickle

class MLP(nn.Module):
    """
    Multi-layer Perceptron
    """
    def __init__(self, fc_dims, input_dim, dropout):
        super(MLP, self).__init__()
        fc_layers = []
        for fc_dim in fc_dims:
            fc_layers.append(nn.Linear(input_dim, fc_dim))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(p=dropout))
            input_dim = fc_dim
        self.fc = nn.Sequential(*fc_layers)

    def forward(self, x):
        return self.fc(x)

class HEA(nn.Module):
    """
    hybrid-expert adaptor
    """
    def __init__(self, ple_arch, inp_dim, dropout):
        super(HEA, self).__init__()
        share_expt_num, spcf_expt_num, expt_arch, task_num = ple_arch
        self.share_expt_net = nn.ModuleList([MLP(expt_arch, inp_dim, dropout) for _ in range(share_expt_num)])
        self.spcf_expt_net = nn.ModuleList([nn.ModuleList([MLP(expt_arch, inp_dim, dropout)
                                                           for _ in range(spcf_expt_num)]) for _ in range(task_num)])
        self.gate_net = nn.ModuleList([nn.Linear(inp_dim, share_expt_num + spcf_expt_num)
                                   for _ in range(task_num)])

    def forward(self, x_list):
        gates = [net(x) for net, x in zip(self.gate_net, x_list)]
        gates = torch.stack(gates, dim=1)
        gates = F.softmax(gates, dim=-1).unsqueeze(dim=2)
        cat_x = torch.stack(x_list, dim=1)
        share_experts = [net(cat_x) for net in self.share_expt_net]
        share_experts = torch.stack(share_experts, dim=2)
        spcf_experts = [torch.stack([net(x) for net in nets], dim=1)
                        for nets, x in zip(self.spcf_expt_net, x_list)]
        spcf_experts = torch.stack(spcf_experts, dim=1)
        experts = torch.cat([share_experts, spcf_experts], dim=2)
        export_mix = torch.matmul(gates, experts).squeeze(dim=2)
        export_mix = torch.split(export_mix, dim=1, split_size_or_sections=1)
        out = [x.squeeze(dim=1) for x in export_mix]
        return out

class KAR(nn.Module):
    """
    Knowledge-Aware Recommendation (KAR) model
    """
    def __init__(self, config, dropout_prob):
        super(KAR, self).__init__()
        self.ple_arch = (2, 2, [1024, 64], 2)
        self.text_expert = HEA(self.ple_arch, 1024, dropout_prob)
        self.dataset_name = config['dataset_name']
        self.fc = nn.Linear(config["embedding_size"]+64, config["embedding_size"])
        self.id2sentence_embedding_init()
        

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

    def forward(self, user_ids, item_ids):
        user_text = self.user_text_embeddings(user)
        item_text = self.item_text_embeddings(next_items)
        
        return user_text_expert, item_text_expert

    def forward(self, user_sparse_embedding, user_dense_embedding, item_sparse_embedding, item_dense_embedding, interaction):
        if user_dense_embedding is None:
            self.user_feature_embeddings = user_sparse_embedding
        else:
            self.user_feature_embeddings = torch.concat([user_sparse_embedding, user_dense_embedding], dim=1)
        if item_dense_embedding is None:
            self.item_feature_embeddings = item_sparse_embedding
        else:
            self.item_feature_embeddings = torch.concat([item_sparse_embedding, item_dense_embedding], dim=1)

        user_ids = interaction['user_id']  # shape: [batch_size]
        item_ids = interaction['item_id']
        
        self.user_sentence_embeddings = self.user_id2sentence_embedding[user_ids]
        self.item_sentence_embeddings = self.item_id2sentence_embedding[item_ids]

        text_embeddings = self.text_expert([self.user_sentence_embeddings, self.item_sentence_embeddings])
        user_text_expert, item_text_expert = text_embeddings[0], text_embeddings[1]

        user_text_expert = user_text_expert.unsqueeze(1)
        user_text_expert = user_text_expert.expand(-1, self.user_feature_embeddings.shape[1], -1)
        item_text_expert = item_text_expert.unsqueeze(1)
        item_text_expert = item_text_expert.expand(-1, self.item_feature_embeddings.shape[1], -1)


        user_embeddings = torch.concat([self.user_feature_embeddings, user_text_expert], dim=-1)
        item_embeddings = torch.concat([self.item_feature_embeddings, item_text_expert], dim=-1)
        all_embeddings = torch.concat([user_embeddings, item_embeddings], dim=1)
        all_embeddings = self.fc(all_embeddings)
       
        return all_embeddings

