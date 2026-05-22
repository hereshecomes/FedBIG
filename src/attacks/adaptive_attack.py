import torch
from typing import Dict, Any, Optional, List


class AdaptiveAttack:

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.scale_factor = config.get('scale_factor', 5.0)
        self.subspace_weight = config.get('subspace_weight', 0.8)
        self.subspace_reg = config.get('subspace_reg', 1e-6)
        self.camouflage_lo = config.get('camouflage_percentile_lo', 15)
        self.camouflage_hi = config.get('camouflage_percentile_hi', 85)
        self.backdoor_weight = config.get('backdoor_weight', 0.5)
        self.norm_ratio = config.get('norm_ratio', 1.2)

    def _project_to_benign_subspace(self, x: torch.Tensor,
                                     centered: torch.Tensor) -> torch.Tensor:
        coeffs = centered @ x
        Gram = centered @ centered.t()
        Gram.diagonal().add_(self.subspace_reg)
        alpha = torch.linalg.solve(Gram, coeffs)
        return centered.t() @ alpha

    def manipulate_update(self, malicious_update: torch.Tensor,
                         benign_updates: Optional[List[torch.Tensor]] = None,
                         global_model_params: Optional[torch.Tensor] = None,
                         **kwargs) -> torch.Tensor:
        if benign_updates is None or len(benign_updates) == 0:
            return malicious_update * self.scale_factor

        if not torch.isfinite(malicious_update).all():
            malicious_update = torch.nan_to_num(
                malicious_update, nan=0.0, posinf=1.0, neginf=-1.0)

        benign_stack = torch.stack(benign_updates)
        finite_mask = torch.isfinite(benign_stack).all(dim=1)
        if not finite_mask.all():
            benign_stack = benign_stack[finite_mask]
            if benign_stack.shape[0] < 2:
                return malicious_update * self.scale_factor

        n_benign = benign_stack.shape[0]
        benign_mean = benign_stack.mean(dim=0)
        u_mal = malicious_update * self.scale_factor

        deviation = u_mal - benign_mean
        centered = benign_stack - benign_mean.unsqueeze(0)

        dev_in_sub = self._project_to_benign_subspace(deviation, centered)
        dev_orth = deviation - dev_in_sub

        u_projected = (benign_mean
                       + dev_in_sub
                       + (1.0 - self.subspace_weight) * dev_orth)

        sorted_benign, _ = torch.sort(benign_stack, dim=0)
        lo_idx = max(0, int(n_benign * self.camouflage_lo / 100))
        hi_idx = min(n_benign - 1,
                     int(n_benign * self.camouflage_hi / 100))
        lo_bound = sorted_benign[lo_idx]
        hi_bound = sorted_benign[hi_idx]
        hi_bound = torch.max(hi_bound, lo_bound + 1e-10)

        u_clamped = torch.clamp(u_projected, min=lo_bound, max=hi_bound)

        backdoor_dir = u_mal - benign_mean
        b_norm = torch.norm(backdoor_dir)
        if b_norm < 1e-8:
            return u_clamped

        backdoor_dir_n = backdoor_dir / b_norm
        orig_proj = torch.dot(deviation, backdoor_dir_n)
        clamp_proj = torch.dot(u_clamped - benign_mean, backdoor_dir_n)
        min_proj = self.backdoor_weight * orig_proj

        if orig_proj > 0 and clamp_proj < min_proj:
            deficit = min_proj - clamp_proj
            margin = (hi_bound - lo_bound) * 0.1
            u_adv = u_clamped + deficit * backdoor_dir_n
            u_adv = torch.clamp(u_adv,
                                min=lo_bound - margin,
                                max=hi_bound + margin)
        else:
            u_adv = u_clamped

        benign_norms = torch.norm(benign_stack, dim=1)
        target_norm = torch.median(benign_norms) * self.norm_ratio
        current_norm = torch.norm(u_adv)
        if current_norm > 1e-8 and target_norm > 1e-8:
            u_adv = u_adv * (target_norm / current_norm)

        if not torch.isfinite(u_adv).all():
            u_adv = torch.nan_to_num(u_adv, nan=0.0, posinf=0.0, neginf=0.0)

        return u_adv
