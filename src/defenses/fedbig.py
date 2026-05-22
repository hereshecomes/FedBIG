import torch
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from scipy.stats import chi2
import logging


class FedBIG:

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}

        self.sketch_dim = self.config.get('sketch_dim', 256)
        self.shrinkage_alpha = self.config.get('shrinkage_alpha', 0.2)
        self.lambda_reg = self.config.get('lambda_reg', 1e-3)
        self.tukey_c_quantile = self.config.get('tukey_c_quantile', 0.95)
        self.ema_beta = self.config.get('ema_beta', 0.9)
        self.w_min = self.config.get('w_min', 1e-4)

        self.use_ema = self.config.get('use_ema', True)
        self.reuse_projection = self.config.get('reuse_projection', True)
        self.seed = self.config.get('seed', 42)

        self.R_matrix = None
        self.ema_mean = None
        self.ema_cov = None
        self.round_count = 0

        self.logger = logging.getLogger(self.__class__.__name__)
        self.eps = 1e-12

    def _generate_srht_matrix(self, r: int, d: int, device: torch.device,
                              dtype: torch.dtype = torch.float32) -> torch.Tensor:
        rng = np.random.RandomState(self.seed)
        R = rng.randn(r, d).astype(np.float32)
        R = R / np.sqrt(r)
        R_tensor = torch.from_numpy(R).to(device=device, dtype=dtype)
        return R_tensor

    def _center_updates(self, updates: List[torch.Tensor]) -> Tuple[List[torch.Tensor], torch.Tensor]:
        mean_update = torch.mean(torch.stack(updates), dim=0)
        centered_updates = [u - mean_update for u in updates]
        return centered_updates, mean_update

    def _random_projection(self, updates: List[torch.Tensor], R: torch.Tensor) -> torch.Tensor:
        updates_matrix = torch.stack(updates)
        sketched = torch.mm(updates_matrix, R.t())
        return sketched

    def _robust_covariance_shrinkage(self, Y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n, r = Y.shape

        distances = torch.norm(Y, dim=1)
        median_dist = torch.median(distances)
        mad = torch.median(torch.abs(distances - median_dist))

        k_factor = 2.0 if n >= 20 else 1.5
        tau = median_dist + k_factor * mad

        weights = torch.clamp(tau / (distances + self.eps), max=1.0)

        weighted_sum = weights.sum() + self.eps
        weighted_Y = Y * weights.unsqueeze(1)
        S_hat = torch.mm(weighted_Y.t(), Y) / weighted_sum

        trace_S = torch.trace(S_hat)
        shrinkage_target = (trace_S / r) * torch.eye(r, device=Y.device)
        C_shrink = (1 - self.shrinkage_alpha) * S_hat + self.shrinkage_alpha * shrinkage_target

        return C_shrink, weights

    def _whiten(self, C: torch.Tensor) -> torch.Tensor:
        r = C.shape[0]
        C_reg = C + self.lambda_reg * torch.eye(r, device=C.device)

        try:
            eigenvalues, eigenvectors = torch.linalg.eigh(C_reg)
            eigenvalues = torch.clamp(eigenvalues, min=self.eps)
            Lambda_inv_sqrt = torch.diag(1.0 / torch.sqrt(eigenvalues))
            W = torch.mm(torch.mm(eigenvectors, Lambda_inv_sqrt), eigenvectors.t())
        except Exception:
            W = torch.eye(r, device=C.device)

        return W

    def _compute_mahalanobis_distances(self, Y: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        Z = torch.mm(Y, W.t())
        distances = torch.sum(Z ** 2, dim=1)
        return distances

    def _tukey_biweight(self, distances: torch.Tensor, c: float) -> torch.Tensor:
        normalized_dist = distances / (c + self.eps)
        weights = torch.where(
            normalized_dist < 1.0,
            (1.0 - normalized_dist ** 2) ** 2,
            torch.zeros_like(normalized_dist)
        )
        return weights

    def _compute_tukey_threshold(self, r: int, n: int) -> float:
        effective_df = min(n - 1, r)
        effective_df = max(effective_df, 1)

        c = chi2.ppf(self.tukey_c_quantile, df=effective_df)

        if n <= 2 * r:
            c = c * 0.7

        return float(c)

    def _ema_update(self, current_mean: torch.Tensor, current_cov: torch.Tensor):
        if self.ema_mean is None:
            self.ema_mean = current_mean.clone()
            self.ema_cov = current_cov.clone()
        else:
            self.ema_mean = self.ema_beta * self.ema_mean + (1 - self.ema_beta) * current_mean
            self.ema_cov = self.ema_beta * self.ema_cov + (1 - self.ema_beta) * current_cov

    def aggregate(self, updates: List[torch.Tensor],
                  global_model: torch.Tensor,
                  **kwargs) -> Tuple[torch.Tensor, Dict[str, Any]]:
        if not updates:
            return torch.zeros_like(global_model), {'method': 'FedBIG', 'error': 'no_updates'}

        n = len(updates)
        d = updates[0].numel()
        device = updates[0].device

        self.round_count += 1

        r = min(self.sketch_dim, d, n - 1)
        r = max(r, 1)

        centered_updates, mean_update = self._center_updates(updates)

        dtype = updates[0].dtype

        if self.R_matrix is None or not self.reuse_projection:
            self.R_matrix = self._generate_srht_matrix(r, d, device, dtype)
        elif self.R_matrix.shape != (r, d):
            self.R_matrix = self._generate_srht_matrix(r, d, device, dtype)

        if self.R_matrix.device != device or self.R_matrix.dtype != dtype:
            self.R_matrix = self.R_matrix.to(device=device, dtype=dtype)

        Y = self._random_projection(centered_updates, self.R_matrix)

        C_shrink, cov_weights = self._robust_covariance_shrinkage(Y)

        W = self._whiten(C_shrink)

        mahal_distances = self._compute_mahalanobis_distances(Y, W)

        c_threshold = self._compute_tukey_threshold(r, n)
        tukey_weights = self._tukey_biweight(mahal_distances, c_threshold)

        tukey_weights = torch.clamp(tukey_weights, min=self.w_min)
        tukey_weights = tukey_weights / (tukey_weights.sum() + self.eps)

        aggregated = sum(w * u for w, u in zip(tukey_weights, updates))

        if self.use_ema:
            current_sketch_mean = Y.mean(dim=0)
            self._ema_update(current_sketch_mean, C_shrink)

        update_stack = torch.stack(updates)
        raw_norms = torch.norm(update_stack, dim=1).cpu().tolist()
        mean_flat = mean_update.flatten()
        mean_norm = torch.norm(mean_flat)
        cosine_sims = [
            (torch.dot(u.flatten(), mean_flat) / (torch.norm(u) * mean_norm + 1e-10)).item()
            for u in updates
        ]

        stats = {
            'method': 'FedBIG',
            'num_clients': n,
            'sketch_dim': r,
            'original_dim': d,
            'shrinkage_alpha': self.shrinkage_alpha,
            'lambda_reg': self.lambda_reg,
            'tukey_threshold': c_threshold,
            'round': self.round_count,
            'avg_tukey_weight': tukey_weights.mean().item(),
            'min_tukey_weight': tukey_weights.min().item(),
            'max_tukey_weight': tukey_weights.max().item(),
            'avg_mahal_dist': mahal_distances.mean().item(),
            'max_mahal_dist': mahal_distances.max().item(),
            'tukey_weights': tukey_weights.cpu().tolist(),
            'mahal_distances': mahal_distances.cpu().tolist(),
            'raw_norms': raw_norms,
            'cosine_similarities': cosine_sims,
            'zero_weight_clients': (tukey_weights <= self.w_min).sum().item()
        }

        return aggregated, stats


def create_fedbig(config: Dict[str, Any] = None) -> FedBIG:
    return FedBIG(config)
