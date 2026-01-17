# src/segmentation/attention/attention_core.py

import torch
import torch.nn.functional as F

def self_attention(x):
    """
    x: (N, D) feature embeddings
    Returns:
        attended_features: (N, D)
        attention_matrix: (N, N)
    """
    D = x.shape[1]

    Q = x
    K = x
    V = x

    scores = torch.matmul(Q, K.T) / (D ** 0.5)
    attention = F.softmax(scores, dim=-1)

    attended = torch.matmul(attention, V)
    return attended, attention
