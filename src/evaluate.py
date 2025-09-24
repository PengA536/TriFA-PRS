#!/usr/bin/env python3
"""
evaluate.py
-----------

Evaluate a trained TriFA‑PRS or baseline model on a dataset.  This script
computes all metrics used in the paper: AUC, NDCG, fairness difference,
average profit, risk exposure, sustainability and transparency loss.  It is
useful for verifying that models achieve the expected trade‑offs.

Example usage:

```bash
python src/evaluate.py --data-file data/synthetic_data.csv --model-checkpoint checkpoints/trifa_prs/model_epoch_10.pt
```
"""

import argparse
import os
import sys
import json
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))  # Allow importing from repository root

from utils import compute_auc, compute_ndcg
from model import TriFAPRSModel


class InteractionDataset(Dataset):
    """Dataset used solely for evaluation (no training split)."""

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

    def __getitem__(self, idx: int) -> Tuple[int, int, np.ndarray, int, float, float, float, float]:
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
        user_ids = torch.as_tensor(user_ids, device=device)
        item_ids = torch.as_tensor(item_ids, device=device)
        context = torch.as_tensor(context, device=device)
        sensitive = torch.as_tensor(sensitive, device=device)
        labels = torch.as_tensor(labels, device=device)
        price = torch.as_tensor(price, device=device)
        cost = torch.as_tensor(cost, device=device)
        carbon = torch.as_tensor(carbon, device=device)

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
    fairness_diff = float(abs(preds_arr[sensitive_arr == 0].mean() - preds_arr[sensitive_arr == 1].mean())) if (sensitive_arr==0).sum() > 0 and (sensitive_arr==1).sum() > 0 else 0.0
    avg_profit = float((preds_arr * price_arr - cost_arr).mean())
    var = np.var(preds_arr)
    tau = 0.95
    threshold_index = int((1 - tau) * len(preds_arr))
    threshold_index = max(0, min(threshold_index, len(preds_arr) - 1))
    sorted_pred = np.sort(preds_arr)
    var_threshold = sorted_pred[-threshold_index - 1]
    tail = sorted_pred[sorted_pred >= var_threshold]
    cvar = tail.mean() if len(tail) > 0 else 0.0
    risk = 0.5 * var + 0.5 * cvar
    sustainability = float((preds_arr * carbon_arr).mean())
    transparency = 0.0
    for name, param in model.named_parameters():
        if param.requires_grad and param.dim() > 1:
            transparency += param.abs().sum().item()

    return {
        'auc': float(auc),
        'ndcg': float(ndcg),
        'fairness': float(fairness_diff),
        'profit': float(avg_profit),
        'risk': float(risk),
        'sustainability': float(sustainability),
        'transparency': float(transparency),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained TriFA‑PRS or baseline model.")
    parser.add_argument('--data-file', type=str, required=True, help='Path to the CSV dataset.')
    parser.add_argument('--model-checkpoint', type=str, required=True, help='Path to the saved model checkpoint (.pt).')
    parser.add_argument('--no-cuda', action='store_true', help='Disable CUDA even if available.')
    args = parser.parse_args()

    use_cuda = torch.cuda.is_available() and not args.no_cuda
    device = torch.device('cuda' if use_cuda else 'cpu')

    # Load checkpoint
    checkpoint = torch.load(args.model_checkpoint, map_location=device)
    user_mapping = checkpoint.get('user_mapping')
    item_mapping = checkpoint.get('item_mapping')
    if user_mapping is None or item_mapping is None:
        raise RuntimeError('Checkpoint does not contain user/item mappings.')

    df = pd.read_csv(args.data_file)
    dataset = InteractionDataset(df, user_mapping, item_mapping)
    loader = DataLoader(dataset, batch_size=1024, shuffle=False)

    # Determine embed and hidden dimensions from checkpoint if possible
    # For simplicity we infer embed_dim from the size of the embedding weights
    model_state_dict = checkpoint['model_state_dict']
    # Extract number of users/items from mapping lengths
    num_users = len(user_mapping)
    num_items = len(item_mapping)
    embed_dim = model_state_dict['user_embedding.weight'].shape[1]
    # Hidden dims cannot be easily inferred; assume architecture from training script: [64, 32]
    model = TriFAPRSModel(num_users=num_users, num_items=num_items,
                          context_dim=3, embed_dim=embed_dim,
                          hidden_dims=[64, 32]).to(device)
    model.load_state_dict(model_state_dict)

    metrics = evaluate(model, loader, device)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()