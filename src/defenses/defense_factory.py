from typing import Dict, Any
from .fedbig import FedBIG, create_fedbig
from .fedbig_ablation import create_fedbig_ablation, FEDBIG_ABLATION_MODES


def create_defense(defense_name: str, config: Dict[str, Any] = None):
    defense_name = defense_name.strip()

    if defense_name == 'FedBIG':
        return create_fedbig(config)
    elif defense_name.startswith('FedBIG_ABL_'):
        ablation_mode = defense_name.replace('FedBIG_ABL_', '').lower()
        return create_fedbig_ablation(ablation_mode, config)
    else:
        raise ValueError(f"Unknown defense method: {defense_name}")
