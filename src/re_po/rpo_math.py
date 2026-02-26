from __future__ import annotations

import torch


def compute_updated_eta(
    prev_eta: torch.Tensor,
    agreement_sums: torch.Tensor,
    annotator_counts: torch.Tensor,
    eta_update_rate: float,
) -> torch.Tensor:
    """Pure helper used by tests and RE-DPO trainer M-step."""
    mask = annotator_counts > 0
    target = prev_eta.clone()
    target[mask] = agreement_sums[mask] / annotator_counts[mask]
    new_eta = (1.0 - eta_update_rate) * prev_eta + eta_update_rate * target
    return new_eta.clamp(1e-10, 1.0 - 1e-10)
