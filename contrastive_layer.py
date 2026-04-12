import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

class ContrastiveLearner(nn.Module):
    def __init__(self, sentence_emb_size, feature_emb_size, temperature):
        super().__init__()
        self.temperature = temperature
        self.sentence_proj = nn.Linear(sentence_emb_size, feature_emb_size)
        self.feature_proj = nn.Linear(feature_emb_size, feature_emb_size)
        
    def forward(self, text_tensor, feature_tensor):
        self.text_emb = self.sentence_proj(text_tensor)
        self.feature_emb = self.feature_proj(feature_tensor)
        return self.text_emb, self.feature_emb
    
    def calculate_loss(self, layer=1):
        if layer == 2:
            text_tensor = self.text_emb.mean(dim=1)
        else:
            text_tensor = self.text_emb
        feature_emb = self.feature_emb.mean(dim=1)

        text_emb = F.normalize(text_tensor, p=2, dim=1)
        feature_emb = F.normalize(feature_emb, p=2, dim=1)
        
        loss = (self.contrastive_loss(text_emb, feature_emb) + 
                self.contrastive_loss(feature_emb, text_emb)) / 2
        return loss
    
    def contrastive_loss(self, anchors, positives):
        sim_matrix = torch.matmul(anchors, positives.T) / self.temperature
        labels = torch.arange(anchors.size(0), device=anchors.device)
        
        loss = F.cross_entropy(sim_matrix, labels)
        return loss

class Enhance_Layer(nn.Module):
    def __init__(self, text_emb_dim, feature_emb_dim):
        super().__init__()
        self.gamma_proj = nn.Linear(text_emb_dim, feature_emb_dim)
        self.beta_proj = nn.Linear(text_emb_dim, feature_emb_dim)

    def forward(self, text_emb, table_emb):
        gamma = F.leaky_relu(self.gamma_proj(text_emb)).unsqueeze(1)
        beta = F.leaky_relu(self.beta_proj(text_emb)).unsqueeze(1)

        enhanced_emb = gamma * table_emb + beta
        enhanced_emb = F.leaky_relu(enhanced_emb)
        return enhanced_emb

class Enhancer(nn.Module):
    def __init__(self, text_emb_dim, feature_emb_dim):
        super().__init__()
        self.enhance_layer = Enhance_Layer(text_emb_dim, feature_emb_dim)

    def forward(self, text_emb, table_emb):
        enhanced_emb = self.enhance_layer(text_emb, table_emb)
        return enhanced_emb