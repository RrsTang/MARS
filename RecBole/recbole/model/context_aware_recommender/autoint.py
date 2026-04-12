# -*- coding: utf-8 -*-
# @Time   : 2020/09/01
# @Author : Shuqing Bian
# @Email  : shuqingbian@gmail.com
# @File   : autoint.py

r"""
AutoInt
################################################
Reference:
    Weiping Song et al. "AutoInt: Automatic Feature Interaction Learning via Self-Attentive Neural Networks"
    in CIKM 2018.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_normal_, constant_
import numpy as np

from recbole.model.abstract_recommender import ContextRecommender
from recbole.model.layers import MLPLayers
import sys, os
current_dir = os.path.dirname(os.path.abspath(__file__))  # 当前文件所在目录
parent_dir = os.path.join(current_dir, '..')  # 上级目录
sys.path.append(parent_dir)  # 添加到搜索路径
from Fusion_layer import FusionLayer

class AutoInt(ContextRecommender):
    """AutoInt is a novel CTR prediction model based on self-attention mechanism,
    which can automatically learn high-order feature interactions in an explicit fashion.

    """

    def __init__(self, config, dataset):
        super(AutoInt, self).__init__(config, dataset)

        # load parameters info
        # 设置注意力机制的输出维度大小
        self.attention_size = config["attention_size"]

        # 设置Dropout的概率，用于防止过拟合
        self.dropout_probs = config["dropout_probs"]

        # 设置模型的层数，即AutoInt模型中注意力层的数量
        self.n_layers = config["n_layers"]

        # 设置多头注意力机制中的头数，用于并行计算注意力
        self.num_heads = config["num_heads"]

        # 设置多层感知机（MLP）的隐藏层大小
        self.mlp_hidden_size = config["mlp_hidden_size"]

        # 设置是否使用残差连接，用于增强模型的表达能力
        self.has_residual = config["has_residual"]

        # define layers and loss
        # 定义一个线性层，将输入的embedding_size维特征映射到attention_size维
        self.att_embedding = nn.Linear(self.embedding_size, self.attention_size)

        # 计算embedding层的输出维度，即特征字段的数量乘以每个字段的embedding大小
        self.embed_output_dim = self.num_feature_field * self.embedding_size

        # 计算attention层的输出维度，即特征字段的数量乘以每个字段的attention大小
        self.atten_output_dim = self.num_feature_field * self.attention_size

        # 定义一个列表，包含MLP层的输入维度以及各隐藏层的维度
        # 第一个元素是embedding层的输出维度，后面是各MLP隐藏层的维度
        size_list = [self.embed_output_dim] + self.mlp_hidden_size

        # 使用MLPLayers类构建MLP层，传入维度列表和dropout概率
        self.mlp_layers = MLPLayers(size_list, dropout=self.dropout_probs[1])

        # multi-head self-attention network
        # 定义 self.self_attns，它是一个包含多个 MultiheadAttention 层的 ModuleList
        # 每个 MultiheadAttention 层的输入维度为 self.attention_size，头数为 self.num_heads，dropout 概率为 self.dropout_probs[0]
        # 该 ModuleList 的总层数为 self.n_layers
        self.self_attns = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    self.attention_size, self.num_heads, dropout=self.dropout_probs[0]
                )
                for _ in range(self.n_layers)
            ]
        )

        # 定义一个全连接层 self.attn_fc，将 self.atten_output_dim 维的输入映射到 1 维的输出
        self.attn_fc = torch.nn.Linear(self.atten_output_dim, 1)

        # 定义一个全连接层 self.deep_predict_layer，将 self.mlp_hidden_size[-1] 维的输入映射到 1 维的输出
        self.deep_predict_layer = nn.Linear(self.mlp_hidden_size[-1], 1)

        # 如果 self.has_residual 为 True，则定义一个全连接层 self.v_res_embedding
        # 将 self.embedding_size 维的输入映射到 self.attention_size 维的输出
        if self.has_residual:
            self.v_res_embedding = torch.nn.Linear(
                self.embedding_size, self.attention_size
            )

        # 定义一个 Dropout 层 self.dropout_layer，其 dropout 概率为 self.dropout_probs[2]
        self.dropout_layer = nn.Dropout(p=self.dropout_probs[2])

        # 定义一个 Sigmoid 激活函数层 self.sigmoid
        self.sigmoid = nn.Sigmoid()

        # 定义损失函数 self.loss，使用带 logits 的二元交叉熵损失 (BCEWithLogitsLoss)
        self.loss = nn.BCEWithLogitsLoss()

        # 对所有模型参数进行初始化，使用 self._init_weights 函数进行初始化
        self.apply(self._init_weights)
        self.fusion_layer = FusionLayer(config, self.embedding_size)
        
    def _init_weights(self, module):
        # 初始化神经网络模块的权重
        if isinstance(module, nn.Embedding):
            # 如果模块是Embedding层，使用Xavier正态分布初始化权重
            xavier_normal_(module.weight.data)
        elif isinstance(module, nn.Linear):
            # 如果模块是Linear层，使用Xavier正态分布初始化权重
            xavier_normal_(module.weight.data)
            if module.bias is not None:
                # 如果有偏置项，将其初始化为0
                constant_(module.bias.data, 0)

    def autoint_layer(self, infeature):
        """Get the attention-based feature interaction score

        Args:
            infeature (torch.FloatTensor): input feature embedding tensor. shape of[batch_size,field_size,embed_dim].

        Returns:
            torch.FloatTensor: Result of score. shape of [batch_size,1] .
        """

        # 计算注意力机制的输入特征
        att_infeature = self.att_embedding(infeature)
        # 转置特征张量以便进行自注意力计算
        cross_term = att_infeature.transpose(0, 1)
        # 通过多层自注意力机制计算交叉项
        for self_attn in self.self_attns:
            cross_term, _ = self_attn(cross_term, cross_term, cross_term)
        # 将交叉项转置回原始形状
        cross_term = cross_term.transpose(0, 1)
        # 如果有残差连接，添加残差项
        if self.has_residual:
            v_res = self.v_res_embedding(infeature)
            cross_term += v_res
        # 通过ReLU激活函数并调整张量形状
        cross_term = F.relu(cross_term).contiguous().view(-1, self.atten_output_dim)
        # 获取批量大小
        batch_size = infeature.shape[0]
        # 计算注意力输出，并与深度预测层的输出相加
        att_output = self.attn_fc(cross_term) + self.deep_predict_layer(
            self.mlp_layers(infeature.view(batch_size, -1))
        )
        return att_output

    def forward(self, interaction):
        # 拼接输入字段的嵌入向量
        autoint_all_embeddings = self.concat_embed_input_fields(
            interaction
        )  # [batch_size, num_field, embed_dim]

        # print(f'autoInt_all_embeddings: {autoint_all_embeddings.shape}')
        if self.fusion_layer.use_fuse:
            user_sparse_embedding, user_dense_embedding, item_sparse_embedding, item_dense_embedding = self.double_tower_embed_input_fields(interaction)
            autoint_all_embeddings = self.fusion_layer(user_sparse_embedding, user_dense_embedding, item_sparse_embedding, item_dense_embedding, interaction)

        # 计算一阶线性项并与自注意力层的输出相加
        output = self.first_order_linear(interaction) + self.autoint_layer(
            autoint_all_embeddings
        )
        # 返回输出，并去除多余的维度
        return output.squeeze(1)

    # def calculate_loss(self, interaction):
    #     # 从交互中获取标签
    #     label = interaction[self.LABEL]
    #     # 计算模型的输出
    #     output = self.forward(interaction)
    #     # 计算损失
    #     return self.loss(output, label)

    def calculate_loss(self, interaction):
        # 从交互中获取标签
        label = interaction[self.LABEL]
        # 计算模型的输出
        output = self.forward(interaction)
        # 计算损失
        original_loss = self.loss(output, label)
        # print(f'original_loss: {original_loss.item()}')
        if self.fusion_layer.use_fuse and self.fusion_layer.begin: 
            return original_loss + self.fusion_layer.calculate_loss()
        return original_loss
    
    def predict(self, interaction):
        # 计算模型的输出并通过sigmoid函数进行预测
        return self.sigmoid(self.forward(interaction))
