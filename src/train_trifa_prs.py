#!/usr/bin/env python3
"""
train_trifa_prs.py
------------------

Training script for the TriFA‑PRS model.  This script loads a CSV dataset,
creates a training and test split, initialises the TriFA‑PRS neural network
along with its adaptive weight hypernetwork, and optimises the model to
balance multiple objectives.  The code prints progress information during
training and evaluates the model on the held‑out test set after each epoch.

Example usage:

```bash
python src/train_trifa_prs.py \
    --data-file data/synthetic_data.csv \
    --output-dir checkpoints/trifa_prs \
    --epochs 10 \
    --batch-size 256 \
    --learning-rate 1e-3
```
"""

import argparse
import os
import sys
import os
import json
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))  # Allow importing from repository root

from utils import (
    compute_fairness_difference,
    compute_transparency_loss,
    compute_profit,
    compute_risk,
    compute_sustainability,
    compute_auc,
    compute_ndcg,
)
from model import TriFAPRSModel, WeightHyperNetwork


class InteractionDataset(Dataset):
    """PyTorch Dataset for user–item interactions."""

    def __init__(self, df: pd.DataFrame, user_mapping: dict, item_mapping: dict):
        self.user_ids = df['user_id'].map(user_mapping).astype(np.int64).to_numpy()
        self.item_ids = df['item_id'].map(item_mapping).astype(np.int64).to_numpy()
        self.context = df[['ctx_0', 'ctx_1', 'ctx_2']].to_numpy(dtype=np.float32)
        self.sensitive = df['sensitive'].to_numpy(dtype=np.int64)
        self.labels = df['label'].to_numpy(dtype=np.float32)
        self.price = df['price'].to_numpy(dtype=np.float32)
        self.cost = df['cost'].to_numpy(dtype=np.float32)
        self.carbon = df['carbon'].to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.user_ids)

    def __getitem__(self, idx: int):
        return (
            self.user_ids[idx],
            self.item_ids[idx],
            self.context[idx],
            self.sensitive[idx],
            self.labels[idx],
            self.price[idx],
            self.cost[idx],
            self.carbon[idx],
        )


def parse_hidden_dims(arg: str) -> List[int]:
    return [int(x) for x in arg.split(',')] if arg else [64, 32]


def train_one_epoch(model: TriFAPRSModel, weight_net: WeightHyperNetwork, loader: DataLoader,
                    optimizer: optim.Optimizer, device: torch.device) -> dict:
    model.train()
    weight_net.train()
    metrics = {
        'accuracy_loss': [],
        'fairness_loss': [],
        'transparency_loss': [],
        'profit_loss': [],
        'risk_loss': [],
        'sustainability_loss': [],
    }

    for batch in tqdm(loader, desc="Train", leave=False):
        user_ids, item_ids, context, sensitive, labels, price, cost, carbon = batch
        user_ids = user_ids.to(device)
        item_ids = item_ids.to(device)
        context = context.to(device)
        sensitive = sensitive.to(device)
        labels = labels.to(device)
        price = price.to(device)
        cost = cost.to(device)
        carbon = carbon.to(device)

        optimizer.zero_grad()

        preds = model(user_ids, item_ids, context, sensitive)

        # Compute individual objective components
        accuracy_loss = nn.functional.binary_cross_entropy(preds, labels)
        fairness_loss = compute_fairness_difference(preds, sensitive)
        transparency_loss = compute_transparency_loss(model)
        _, profit_loss = compute_profit(preds, price, cost)
        risk_loss = compute_risk(preds)
        sustainability_loss = compute_sustainability(preds, carbon)

        # Collect metrics for logging
        metrics['accuracy_loss'].append(accuracy_loss.item())
        metrics['fairness_loss'].append(fairness_loss.item())
        metrics['transparency_loss'].append(transparency_loss.item())
        metrics['profit_loss'].append(profit_loss.item())
        metrics['risk_loss'].append(risk_loss.item())
        metrics['sustainability_loss'].append(sustainability_loss.item())

        # Form the objective vector.  Normalize transparency loss to prevent dominating
        obj_vec = torch.stack([
            accuracy_loss,
            fairness_loss,
            transparency_loss / 100.0,
            profit_loss,
            risk_loss,
            sustainability_loss,
        ])

        # Compute adaptive weights
        weights = weight_net(obj_vec.detach())  # detach to avoid second‑order gradients
        scalar_loss = torch.dot(weights, obj_vec)

        scalar_loss.backward()
        optimizer.step()

    # Compute mean metrics over the epoch
    for key in metrics:
        metrics[key] = float(np.mean(metrics[key]))
    return metrics


@torch.no_grad()
def evaluate(model: TriFAPRSModel, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    labels_list = []
    preds_list = []
    sensitive_list = []
    price_list = []
    cost_list = []
    carbon_list = []

    for batch in loader:
        user_ids, item_ids, context, sensitive, labels, price, cost, carbon = batch
        user_ids = user_ids.to(device)
        item_ids = item_ids.to(device)
        context = context.to(device)
        sensitive = sensitive.to(device)
        labels = labels.to(device)
        price = price.to(device)
        cost = cost.to(device)
        carbon = carbon.to(device)

        preds = model(user_ids, item_ids, context, sensitive)
        labels_list.append(labels.cpu().numpy())
        preds_list.append(preds.cpu().numpy())
        sensitive_list.append(sensitive.cpu().numpy())
        price_list.append(price.cpu().numpy())
        cost_list.append(cost.cpu().numpy())
        carbon_list.append(carbon.cpu().numpy())

    labels_arr = np.concatenate(labels_list)
    preds_arr = np.concatenate(preds_list)
    sensitive_arr = np.concatenate(sensitive_list)
    price_arr = np.concatenate(price_list)
    cost_arr = np.concatenate(cost_list)
    carbon_arr = np.concatenate(carbon_list)

    # Compute metrics
    auc = compute_auc(labels_arr, preds_arr)
    ndcg = compute_ndcg(labels_arr, preds_arr, k=100)
    # Fairness difference
    fairness_loss = float(abs(preds_arr[sensitive_arr == 0].mean() - preds_arr[sensitive_arr == 1].mean())) if (sensitive_arr==0).sum() > 0 and (sensitive_arr==1).sum() > 0 else 0.0
    # Profit (average positive value)
    profit = np.mean(preds_arr * price_arr - cost_arr)
    # Risk exposure (variance + CVaR)
    var = np.var(preds_arr)
    # CVaR for top tail (assumes high predictions riskier)
    tau = 0.95
    threshold_index = int((1 - tau) * len(preds_arr))
    threshold_index = max(0, min(threshold_index, len(preds_arr) - 1))
    sorted_pred = np.sort(preds_arr)
    var_threshold = sorted_pred[-threshold_index - 1]
    tail = sorted_pred[sorted_pred >= var_threshold]
    cvar = tail.mean() if len(tail) > 0 else 0.0
    risk = 0.5 * var + 0.5 * cvar
    # Sustainability (average carbon * prediction)
    sustainability = float((preds_arr * carbon_arr).mean())
    # Transparency (sum of absolute weights)
    transparency = 0.0
    for name, param in model.named_parameters():
        if param.requires_grad and param.dim() > 1:
            transparency += param.abs().sum().item()

    return {
        'auc': float(auc),
        'ndcg': float(ndcg),
        'fairness': float(fairness_loss),
        'profit': float(profit),
        'risk': float(risk),
        'sustainability': float(sustainability),
        'transparency': float(transparency),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the TriFA‑PRS model with multiple objectives.")
    parser.add_argument('--data-file', type=str, required=True, help='Path to the CSV dataset file.')
    parser.add_argument('--output-dir', type=str, default='checkpoints/trifa_prs', help='Directory to save model checkpoints and logs.')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs.')
    parser.add_argument('--batch-size', type=int, default=256, help='Mini‑batch size for training.')
    parser.add_argument('--learning-rate', type=float, default=1e-3, help='Learning rate for the optimizer.')
    parser.add_argument('--embed-dim', type=int, default=32, help='Dimensionality of user/item embeddings.')
    parser.add_argument('--hidden-dims', type=str, default='64,32', help='Comma‑separated hidden layer sizes.')
    parser.add_argument('--weight-hidden-dim', type=int, default=16, help='Hidden dimension for the weight hypernetwork.')
    parser.add_argument('--train-split', type=float, default=0.8, help='Proportion of data to use for training (rest used for testing).')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility.')
    parser.add_argument('--no-cuda', action='store_true', help='Disable CUDA even if available.')
    args = parser.parse_args()

    # Set up device and random seed
    use_cuda = torch.cuda.is_available() and not args.no_cuda
    device = torch.device('cuda' if use_cuda else 'cpu')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load dataset
    df = pd.read_csv(args.data_file)
    # Create mappings for users and items (in case IDs are not contiguous)
    unique_users = df['user_id'].unique()
    unique_items = df['item_id'].unique()
    user_mapping = {u: i for i, u in enumerate(unique_users)}
    item_mapping = {i: j for j, i in enumerate(unique_items)}

    dataset = InteractionDataset(df, user_mapping, item_mapping)
    train_size = int(len(dataset) * args.train_split)
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size], generator=torch.Generator().manual_seed(args.seed))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Initialise model and weight hypernetwork
    model = TriFAPRSModel(num_users=len(unique_users), num_items=len(unique_items),
                          context_dim=3, embed_dim=args.embed_dim,
                          hidden_dims=parse_hidden_dims(args.hidden_dims)).to(device)
    weight_net = WeightHyperNetwork(num_objectives=6, hidden_dim=args.weight_hidden_dim).to(device)

    # Optimiser (jointly optimises model and weight network parameters)
    optimizer = optim.Adam(list(model.parameters()) + list(weight_net.parameters()), lr=args.learning_rate)

    # Training loop
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_metrics = train_one_epoch(model, weight_net, train_loader, optimizer, device)
        print("Training metrics:")
        for k, v in train_metrics.items():
            print(f"  {k}: {v:.6f}")

        # Evaluate on test set
        eval_metrics = evaluate(model, test_loader, device)
        print("Evaluation metrics:")
        for k, v in eval_metrics.items():
            if k in ['auc', 'ndcg']:
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v:.6f}")

        # Save checkpoint
        checkpoint_path = os.path.join(args.output_dir, f"model_epoch_{epoch}.pt")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'weight_net_state_dict': weight_net.state_dict(),
            'user_mapping': user_mapping,
            'item_mapping': item_mapping,
            'train_metrics': train_metrics,
            'eval_metrics': eval_metrics,
        }, checkpoint_path)
        print(f"Saved model checkpoint to {checkpoint_path}")

    # Save final metrics to JSON for convenience
    metrics_file = os.path.join(args.output_dir, 'final_metrics.json')
    with open(metrics_file, 'w') as f:
        json.dump(eval_metrics, f, indent=2)
    print(f"Final metrics saved to {metrics_file}")


if __name__ == '__main__':
    main()