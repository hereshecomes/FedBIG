import torch
from typing import Dict, Any, Optional, List


class EnhancedAdaptiveAttack:

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.scale_factor = config.get('scale_factor', 5.0)
        self.dispersion_k = config.get('dispersion_k', 2.5)
        self.camouflage_lo = config.get('camouflage_percentile_lo', 3)
        self.camouflage_hi = config.get('camouflage_percentile_hi', 97)
        self.norm_ratio = config.get('norm_ratio', 1.3)
        self.backdoor_preserve_ratio = config.get('backdoor_preserve_ratio', 0.3)

        self.eps = 1e-8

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
        benign_std = benign_stack.std(dim=0).clamp(min=self.eps)

        u_mal = malicious_update * self.scale_factor

        deviation = u_mal - benign_mean
        z_scores = deviation / benign_std
        z_clipped = torch.clamp(z_scores, -self.dispersion_k, self.dispersion_k)
        u_vwd = benign_mean + z_clipped * benign_std

        lo_idx = max(0, int(n_benign * self.camouflage_lo / 100))
        hi_idx = min(n_benign - 1,
                     int(n_benign * self.camouflage_hi / 100))
        if lo_idx == 0 and hi_idx == n_benign - 1:
            lo_bound = benign_stack.min(dim=0).values
            hi_bound = benign_stack.max(dim=0).values
        elif lo_idx == 0:
            lo_bound = benign_stack.min(dim=0).values
            hi_bound = benign_stack.kthvalue(hi_idx + 1, dim=0).values
        else:
            lo_bound = benign_stack.kthvalue(lo_idx + 1, dim=0).values
            hi_bound = benign_stack.kthvalue(hi_idx + 1, dim=0).values
        hi_bound = torch.max(hi_bound, lo_bound + 1e-10)

        u_clamped = torch.clamp(u_vwd, min=lo_bound, max=hi_bound)

        backdoor_dir = u_mal - benign_mean
        b_norm = torch.norm(backdoor_dir)
        if b_norm > self.eps:
            backdoor_dir_n = backdoor_dir / b_norm
            orig_proj = torch.dot(deviation, backdoor_dir_n)
            clamp_proj = torch.dot(u_clamped - benign_mean, backdoor_dir_n)
            min_proj = self.backdoor_preserve_ratio * orig_proj

            if orig_proj > 0 and clamp_proj < min_proj:
                deficit = min_proj - clamp_proj
                margin = (hi_bound - lo_bound) * 0.15
                u_adv = u_clamped + deficit * backdoor_dir_n
                u_adv = torch.clamp(u_adv,
                                    min=lo_bound - margin,
                                    max=hi_bound + margin)
            else:
                u_adv = u_clamped
        else:
            u_adv = u_clamped

        del lo_bound, hi_bound

        benign_norms = torch.norm(benign_stack, dim=1)
        target_norm = torch.median(benign_norms) * self.norm_ratio
        current_norm = torch.norm(u_adv)
        if current_norm > self.eps and target_norm > self.eps:
            u_adv = u_adv * (target_norm / current_norm)

        if not torch.isfinite(u_adv).all():
            u_adv = torch.nan_to_num(u_adv, nan=0.0, posinf=0.0, neginf=0.0)

        return u_adv
