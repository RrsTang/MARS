# -*- coding: utf-8 -*-
# @Time   : 2020/7/8
# @Author : Shanlei Mu
# @Email  : slmu@ruc.edu.cn
# @File   : deepfm.py

# UPDATE:
# @Time   : 2020/8/14
# @Author : Zihan Lin
# @Email  : linzihan.super@foxmain.com

r"""
DeepFM
################################################
Reference:
    Huifeng Guo et al. "DeepFM: A Factorization-Machine based Neural Network for CTR Prediction." in IJCAI 2017.
"""

import torch.nn as nn
from torch.nn.init import xavier_normal_, constant_

from recbole.model.abstract_recommender import ContextRecommender
from recbole.model.layers import BaseFactorizationMachine, MLPLayers
import numpy as np

import sys, os
current_dir = os.path.dirname(os.path.abspath(__file__))  # 当前文件所在目录
parent_dir = os.path.join(current_dir, '..')  # 上级目录
sys.path.append(parent_dir)  # 添加到搜索路径
from Fusion_layer import FusionLayer

class DeepFM(ContextRecommender):
    """DeepFM is a DNN enhanced FM which both use a DNN and a FM to calculate feature interaction.
    Also DeepFM can be seen as a combination of FNN and FM.

    """

    def __init__(self, config, dataset):
        super(DeepFM, self).__init__(config, dataset)

        # load parameters info
        self.mlp_hidden_size = config["mlp_hidden_size"]
        self.dropout_prob = config["dropout_prob"]

        # define layers and loss
        self.fm = BaseFactorizationMachine(reduce_sum=True)
        size_list = [
            self.embedding_size * self.num_feature_field
        ] + self.mlp_hidden_size
        self.mlp_layers = MLPLayers(size_list, self.dropout_prob)
        self.deep_predict_layer = nn.Linear(
            self.mlp_hidden_size[-1], 1
        )  # Linear product to the final score
        self.sigmoid = nn.Sigmoid()
        self.loss = nn.BCEWithLogitsLoss()
        # parameters initialization
        self.apply(self._init_weights)
        self.fusion_layer = FusionLayer(config, self.embedding_size)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            xavier_normal_(module.weight.data)
        elif isinstance(module, nn.Linear):
            xavier_normal_(module.weight.data)
            if module.bias is not None:
                constant_(module.bias.data, 0)

    def forward(self, interaction):
        deepfm_all_embeddings = self.concat_embed_input_fields(
            interaction
        )  # [batch_size, num_field, embed_dim]

        
        if self.fusion_layer.use_fuse:
            user_sparse_embedding, user_dense_embedding, item_sparse_embedding, item_dense_embedding = self.double_tower_embed_input_fields(interaction)
            auged_deepfm_all_embeddings = self.fusion_layer(user_sparse_embedding, user_dense_embedding, item_sparse_embedding, item_dense_embedding, interaction)
            # deepfm_all_embeddings = self.fusion_layer(feature_name_list, deepfm_all_embeddings, interaction)
        else:
            auged_deepfm_all_embeddings = deepfm_all_embeddings

        batch_size = auged_deepfm_all_embeddings.shape[0]
        y_fm = self.first_order_linear(interaction) + self.fm(deepfm_all_embeddings)

        y_deep = self.deep_predict_layer(
            self.mlp_layers(auged_deepfm_all_embeddings.view(batch_size, -1))
        )
        y = y_fm + y_deep
        return y.squeeze(-1)

    def calculate_loss(self, interaction):
        label = interaction[self.LABEL]
        output = self.forward(interaction)
        original_loss =  self.loss(output, label)
        # print(f'original_loss: {original_loss.item()}')
        if self.fusion_layer.use_fuse and self.fusion_layer.begin: 
            return original_loss + self.fusion_layer.calculate_loss()
        return original_loss
    

    def predict(self, interaction):
        return self.sigmoid(self.forward(interaction))

    

    

    