"""
model.py
--------

Defines the PyTorch modules used by TriFA‑PRS.  The main model contains
embedding layers for users and items, fully connected layers for feature
fusion and a sigmoid output for click prediction.  The weight hypernetwork
consumes the current objective values and produces a normalised weight vector
for combining the objectives into a scalar loss.
"""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F


class TriFAPRSModel(nn.Module):
    """Neural network for predicting click probabilities in TriFA‑PRS.

    The model embeds users and items and concatenates these embeddings with
    contextual features and the sensitive attribute.  The concatenated vector
    passes through a sequence of hidden layers and a final sigmoid output
    produces the click probability.
    """

    def __init__(self, num_users: int, num_items: int, context_dim: int = 3,
                 embed_dim: int = 32, hidden_dims: List[int] = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 32]
        self.num_users = num_users
        self.num_items = num_items
        self.context_dim = context_dim
        self.embed_dim = embed_dim

        # Embeddings for users and items
        self.user_embedding = nn.Embedding(num_embeddings=num_users, embedding_dim=embed_dim)
        self.item_embedding = nn.Embedding(num_embeddings=num_items, embedding_dim=embed_dim)

        # Input dimension: user_embed + item_embed + context_features + sensitive (1)
        input_dim = 2 * embed_dim + context_dim + 1

        # Build hidden layers
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim
        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor,
                context: torch.Tensor, sensitive: torch.Tensor) -> torch.Tensor:
        """Forward pass to compute click probability.

        Args:
            user_ids: tensor of shape `(batch_size,)` containing user IDs.
            item_ids: tensor of shape `(batch_size,)` containing item IDs.
            context: tensor of shape `(batch_size, context_dim)` with contextual features.
            sensitive: tensor of shape `(batch_size,)` with binary sensitive attribute.

        Returns:
            Tensor of shape `(batch_size,)` with predicted click probabilities in [0, 1].
        """
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        sensitive = sensitive.unsqueeze(-1).float()
        x = torch.cat([user_emb, item_emb, context, sensitive], dim=-1)
        logits = self.layers(x).squeeze(-1)
        return torch.sigmoid(logits)


class WeightHyperNetwork(nn.Module):
    """Adaptive weight hypernetwork for combining multiple objectives.

    Given a vector of objective values, this network produces a softmax‑normalised
    vector of weights.  The objective values are expected to be normalised or
    at least roughly on the same scale.  Increasing the hidden dimension can
    yield more expressive weighting strategies.
    """

    def __init__(self, num_objectives: int = 6, hidden_dim: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(num_objectives, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_objectives)

    def forward(self, objectives: torch.Tensor) -> torch.Tensor:
        """Compute adaptive weights from objective values.

        Args:
            objectives: tensor of shape `(num_objectives,)`.

        Returns:
            Tensor of shape `(num_objectives,)` representing weights that sum to 1.
        """
        x = F.relu(self.fc1(objectives))
        x = self.fc2(x)
        return F.softmax(x, dim=-1)