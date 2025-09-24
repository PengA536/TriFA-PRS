#!/usr/bin/env python3
"""
generate_data.py
-----------------

This script generates a synthetic dataset for training and evaluating the TriFA‑PRS
model.  The data simulates user–item interactions in an e‑commerce context,
including contextual features, a sensitive attribute, binary click labels and
financial/environmental variables (price, cost and carbon footprint).  The
probability of a click is influenced by user and item latent factors as well as
the sensitive attribute, introducing bias into the labels.

Usage:
    python generate_data.py --num-users 1000 --num-items 1000 \
        --num-samples 10000 --output-file synthetic_data.csv

The script will create a CSV file with one row per interaction.  Columns:

* `user_id` – integer ID of the user (0 ≤ id < num_users)
* `item_id` – integer ID of the item (0 ≤ id < num_items)
* `ctx_0`, `ctx_1`, `ctx_2` – contextual features (real numbers in [0, 1])
* `sensitive` – binary sensitive attribute (0 or 1)
* `label` – ground‑truth click (0 or 1)
* `price` – simulated item price
* `cost` – simulated cost (fraction of price)
* `carbon` – simulated carbon footprint or ESG impact

The random seed is fixed by default for reproducibility.  You can change it
via the `--seed` option.
"""

import argparse
import numpy as np
import pandas as pd


def generate_synthetic_dataset(num_users: int, num_items: int, num_samples: int, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic dataset of user–item interactions.

    Args:
        num_users: number of unique users.
        num_items: number of unique items.
        num_samples: total number of interactions (rows) to generate.
        seed: random seed for reproducibility.

    Returns:
        A pandas DataFrame with the synthetic interactions.
    """
    rng = np.random.default_rng(seed)

    # Assign latent factors to users and items
    user_latent = rng.normal(0, 1, size=(num_users, 5))
    item_latent = rng.normal(0, 1, size=(num_items, 5))

    # Prepare arrays for the interactions
    user_ids = rng.integers(low=0, high=num_users, size=num_samples)
    item_ids = rng.integers(low=0, high=num_items, size=num_samples)

    # Contextual features (three per interaction)
    ctx = rng.uniform(0, 1, size=(num_samples, 3))

    # Sensitive attribute (binary)
    sensitive = rng.binomial(1, 0.5, size=num_samples)

    # Price and cost variables
    base_price = rng.uniform(5, 100, size=num_items)
    # Cost is a fraction of price (between 30% and 70%)
    base_cost = base_price * rng.uniform(0.3, 0.7, size=num_items)
    # Carbon emission (between 0 and 1)
    base_carbon = rng.uniform(0, 1, size=num_items)

    # Compute the click probability for each interaction
    # The probability depends on the dot product of latent factors and context
    # plus a bias term for the sensitive attribute to induce unfairness.
    latent_interaction = np.einsum('ij,ij->i', user_latent[user_ids], item_latent[item_ids])
    context_effect = ctx @ rng.normal(0, 0.5, size=3)
    sensitive_effect = 0.5 * sensitive  # positive bias for sensitive==1
    logits = latent_interaction + context_effect + sensitive_effect
    click_prob = 1 / (1 + np.exp(-logits))

    labels = rng.binomial(1, click_prob)

    # Assemble DataFrame
    df = pd.DataFrame({
        'user_id': user_ids,
        'item_id': item_ids,
        'ctx_0': ctx[:, 0],
        'ctx_1': ctx[:, 1],
        'ctx_2': ctx[:, 2],
        'sensitive': sensitive,
        'label': labels,
    })

    # Attach price, cost and carbon to each item
    df['price'] = base_price[df['item_id'].values]
    df['cost'] = base_cost[df['item_id'].values]
    df['carbon'] = base_carbon[df['item_id'].values]

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic dataset for TriFA‑PRS training.")
    parser.add_argument('--num-users', type=int, default=1000, help='Number of users in the dataset.')
    parser.add_argument('--num-items', type=int, default=1000, help='Number of items in the dataset.')
    parser.add_argument('--num-samples', type=int, default=10000, help='Total number of interactions to generate.')
    parser.add_argument('--output-file', type=str, required=True, help='Path to save the generated CSV file.')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility.')
    args = parser.parse_args()

    df = generate_synthetic_dataset(
        num_users=args.num_users,
        num_items=args.num_items,
        num_samples=args.num_samples,
        seed=args.seed,
    )

    df.to_csv(args.output_file, index=False)
    print(f"Synthetic dataset with {len(df)} interactions written to {args.output_file}")


if __name__ == '__main__':
    main()