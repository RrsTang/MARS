import torch.nn as nn
from torch.autograd import Function
from torch.nn.utils.spectral_norm import spectral_norm

class GradientReversalFn(Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()
    
    @staticmethod
    def backward(ctx, grad_output):
        grad_input = grad_output.neg() * ctx.lambda_
        return grad_input, None

class Discriminator(nn.Module):
    def __init__(self, embedding_dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim if hidden_dim is not None else embedding_dim // 2
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    
    def train_mode(self):
        for param in self.parameters():
            param.requires_grad = True

    def eval_mode(self):
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, emb):
        feature_scores = emb.mean(dim=1)
        prob = self.mlp(feature_scores)
        return prob
    
