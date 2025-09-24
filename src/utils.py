"""
utils.py
--------

Helper functions for computing metrics used by the TriFA‑PRS framework.

The metrics defined here include fairness difference, transparency loss, profit
calculation, risk exposure, sustainability and standard recommendation metrics
such as AUC and NDCG.  They can be reused both during training and
evaluation.
"""

from typing import Tuple
import torch
import numpy as np
from sklearn.metrics import roc_auc_score, ndcg_score


def compute_fairness_difference(pred: torch.Tensor, sensitive: torch.Tensor) -> torch.Tensor:
    """Compute the absolute difference in average predictions between sensitive groups.

    Args:
        pred: predicted probabilities (batch_size).
        sensitive: binary sensitive attribute (batch_size).

    Returns:
        A scalar tensor containing the absolute difference between the mean
        predictions for the two sensitive groups.  If one group is absent in
        the batch the difference is zero to avoid NaNs.
    """
    mask0 = (sensitive == 0)
    mask1 = (sensitive == 1)
    if mask0.sum() > 0:
        mean0 = pred[mask0].mean()
    else:
        mean0 = torch.tensor(0.0, device=pred.device)
    if mask1.sum() > 0:
        mean1 = pred[mask1].mean()
    else:
        mean1 = torch.tensor(0.0, device=pred.device)
    return torch.abs(mean0 - mean1)


def compute_transparency_loss(model: torch.nn.Module) -> torch.Tensor:
    """Compute an L1 regularisation term over model parameters.

    Args:
        model: a PyTorch model whose parameters will be regularised.

    Returns:
        A scalar tensor representing the sum of absolute values of all weights.
    """
    l1 = torch.tensor(0.0, device=next(model.parameters()).device)
    for name, param in model.named_parameters():
        # Bias parameters are not included in the transparency loss
        if param.requires_grad and param.dim() > 1:
            l1 += param.abs().sum()
    return l1


def compute_profit(pred: torch.Tensor, price: torch.Tensor, cost: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute profit per sample and its negative mean for optimisation.

    Profit is defined as predicted click probability multiplied by price minus
    cost.  During training we minimise the negative mean profit to maximise
    profitability.

    Args:
        pred: predicted probabilities (batch_size).
        price: price values (batch_size).
        cost: cost values (batch_size).

    Returns:
        A tuple `(profit, negative_mean_profit)`.  The first element is the
        profit per sample (tensor of shape `(batch_size,)`), and the second is
        a scalar tensor equal to `-profit.mean()`, which can be added to the
        loss.
    """
    profit = pred * price - cost
    neg_mean_profit = -profit.mean()
    return profit, neg_mean_profit


def compute_risk(pred: torch.Tensor, alpha1: float = 0.5, alpha2: float = 0.5, tau: float = 0.95) -> torch.Tensor:
    """Compute the risk exposure as a combination of variance and CVaR.

    The risk objective encourages the model to produce stable (low variance)
    predictions and to avoid high tail values (via CVaR).  It is assumed
    smaller predictions correspond to safer decisions.  Increasing alpha2
    places more emphasis on the tail risk.

    Args:
        pred: predicted probabilities (batch_size).
        alpha1: weight on the variance component.
        alpha2: weight on the CVaR component.
        tau: quantile threshold for VaR (e.g. 0.95).

    Returns:
        A scalar tensor representing the risk exposure of the batch.
    """
    # Variance of predictions
    var = torch.var(pred, unbiased=False)

    # Compute VaR and CVaR.  Higher predictions correspond to riskier events.
    # VaR is the tau‑quantile of the predictions.
    sorted_pred, _ = torch.sort(pred)
    index = int((1 - tau) * len(sorted_pred))  # (1-tau) because we want high tail
    index = max(0, min(index, len(sorted_pred) - 1))
    var_threshold = sorted_pred[-index - 1]
    tail = sorted_pred[sorted_pred >= var_threshold]
    if tail.numel() > 0:
        cvar = tail.mean()
    else:
        cvar = torch.tensor(0.0, device=pred.device)

    return alpha1 * var + alpha2 * cvar


def compute_sustainability(pred: torch.Tensor, carbon: torch.Tensor) -> torch.Tensor:
    """Compute the expected carbon impact weighted by the recommendation probability.

    A larger value indicates greater environmental impact, so it should be
    minimised during training.

    Args:
        pred: predicted probabilities (batch_size).
        carbon: carbon emission or ESG impact of each item (batch_size).

    Returns:
        A scalar tensor representing the mean carbon impact.
    """
    return (carbon * pred).mean()


def compute_auc(labels: np.ndarray, preds: np.ndarray) -> float:
    """Compute ROC AUC score.

    Args:
        labels: ground truth binary labels.
        preds: predicted probabilities.

    Returns:
        AUC score between 0 and 1.  If only one class is present, returns 0.5.
    """
    try:
        return roc_auc_score(labels, preds)
    except ValueError:
        # If only one class present in y_true, AUC is undefined; return 0.5.
        return 0.5


def compute_ndcg(labels: np.ndarray, preds: np.ndarray, k: int = 100) -> float:
    """Compute the Normalised Discounted Cumulative Gain (NDCG) at k.

    The function treats the entire dataset as a single ranked list.  For
    datasets with multiple users and items it is common to compute NDCG per
    user, but here we use a global ranking for simplicity.

    Args:
        labels: ground truth binary labels.
        preds: predicted probabilities.
        k: rank cutoff (default: 100).  Set to a value <= number of samples.

    Returns:
        NDCG score between 0 and 1.
    """
    # Reshape to (1, n_samples) for sklearn.ndcg_score
    labels = labels.reshape(1, -1)
    preds = preds.reshape(1, -1)
    # Truncate or pad k to the number of samples
    n_samples = labels.shape[1]
    k = min(k, n_samples)
    try:
        return float(ndcg_score(labels, preds, k=k))
    except Exception:
        return 0.0
