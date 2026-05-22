import torch
import numpy as np
from typing import List, Dict, Any, Tuple
from scipy.stats import chi2
import logging

from .fedbig import FedBIG


FEDBIG_ABLATION_MODES = [
    "full",
    "no_center",
    "no_rank_cap",
    "no_mad_scatter",
    "no_shrinkage",
    "no_whitening",
    "no_tukey",
    "no_floor",
]


class FedBIGAblation(FedBIG):

    def __init__(self, config: Dict[str, Any] = None, ablation_mode: str = "full"):
        super().__init__(config)
        self.ablation_mode = ablation_mode
        self.logger = logging.getLogger(f"FedBIGAblation_{ablation_mode}")

        if ablation_mode == "no_shrinkage":
            self.shrinkage_alpha = 0.0
        elif ablation_mode == "no_floor":
            self.w_min = 0.0

    def aggregate(self, updates: List[torch.Tensor],
                  global_model: torch.Tensor,
                  **kwargs) -> Tuple[torch.Tensor, Dict[str, Any]]:
        if not updates:
            return torch.zeros_like(global_model), {'method': 'FedBIG_ablation', 'error': 'no_updates'}

        n = len(updates)
        d = updates[0].numel()
        device = updates[0].device
        dtype = updates[0].dtype

        self.round_count += 1

        if self.ablation_mode == "no_rank_cap":
            r = min(self.sketch_dim, d)
        else:
            r = min(self.sketch_dim, d, n - 1)
        r = max(r, 1)

        if self.ablation_mode == "no_center":
            centered_updates = updates
            mean_update = torch.zeros(d, device=device, dtype=dtype)
        else:
            centered_updates, mean_update = self._center_updates(updates)

        if self.R_matrix is None or not self.reuse_projection:
            self.R_matrix = self._generate_srht_matrix(r, d, device, dtype)
        elif self.R_matrix.shape != (r, d):
            self.R_matrix = self._generate_srht_matrix(r, d, device, dtype)
        if self.R_matrix.device != device or self.R_matrix.dtype != dtype:
            self.R_matrix = self.R_matrix.to(device=device, dtype=dtype)

        Y = self._random_projection(centered_updates, self.R_matrix)

        if self.ablation_mode == "no_mad_scatter":
            C_shrink, cov_weights = self._sample_covariance_no_mad(Y)
        else:
            C_shrink, cov_weights = self._robust_covariance_shrinkage(Y)

        if self.ablation_mode == "no_whitening":
            W = torch.eye(r, device=device, dtype=dtype)
        else:
            W = self._whiten(C_shrink)

        mahal_distances = self._compute_mahalanobis_distances(Y, W)

        if self.ablation_mode == "no_tukey":
            tukey_weights = torch.ones(n, device=device, dtype=dtype) / n
        else:
            c_threshold = self._compute_tukey_threshold(r, n)
            tukey_weights = self._tukey_biweight(mahal_distances, c_threshold)
            tukey_weights = torch.clamp(tukey_weights, min=self.w_min)
            tukey_weights = tukey_weights / (tukey_weights.sum() + self.eps)

        aggregated = sum(w * u for w, u in zip(tukey_weights, updates))

        if self.use_ema:
            current_sketch_mean = Y.mean(dim=0)
            self._ema_update(current_sketch_mean, C_shrink)

        stats = {
            'method': f'FedBIG_ablation_{self.ablation_mode}',
            'num_clients': n,
            'sketch_dim': r,
            'original_dim': d,
            'round': self.round_count,
            'avg_tukey_weight': tukey_weights.mean().item(),
            'min_tukey_weight': tukey_weights.min().item(),
            'max_tukey_weight': tukey_weights.max().item(),
            'avg_mahal_dist': mahal_distances.mean().item(),
            'max_mahal_dist': mahal_distances.max().item(),
            'tukey_weights': tukey_weights.cpu().tolist(),
            'mahal_distances': mahal_distances.cpu().tolist(),
            'zero_weight_clients': (tukey_weights <= self.w_min).sum().item(),
        }

        return aggregated, stats

    def _sample_covariance_no_mad(self, Y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n, r = Y.shape
        weights = torch.ones(n, device=Y.device, dtype=Y.dtype)
        S_hat = torch.mm(Y.t(), Y) / n
        trace_S = torch.trace(S_hat)
        shrinkage_target = (trace_S / r) * torch.eye(r, device=Y.device, dtype=Y.dtype)
        C_shrink = (1 - self.shrinkage_alpha) * S_hat + self.shrinkage_alpha * shrinkage_target
        return C_shrink, weights


def create_fedbig_ablation(ablation_mode: str, config: Dict[str, Any] = None) -> FedBIGAblation:
    if ablation_mode not in FEDBIG_ABLATION_MODES:
        raise ValueError(f"Unknown ablation mode: {ablation_mode}. Available: {FEDBIG_ABLATION_MODES}")
    return FedBIGAblation(config, ablation_mode=ablation_mode)
