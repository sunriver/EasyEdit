from dataclasses import dataclass, field
from typing import List, Optional
import yaml

from ...utils import HyperParams
from ...utils.gate_steer import (
    DEFAULT_ALPHA_MAX,
    DEFAULT_ETA,
    DEFAULT_GAMMA,
    DEFAULT_KI,
    DEFAULT_KP,
    DEFAULT_Q,
    DEFAULT_RANK,
    DEFAULT_TAU,
)


@dataclass
class ApplyGateSteerHyperParams(HyperParams):
    alg_name: str = "gate_steer"
    layers: List[int] = field(default_factory=lambda: [20])
    multipliers: List[float] = field(default_factory=lambda: [1.0])
    steer_vector_load_dir: str = None
    multiple_choice: bool = False
    tau: float = DEFAULT_TAU
    k_p: float = DEFAULT_KP
    k_i: float = DEFAULT_KI
    gamma: float = DEFAULT_GAMMA
    eta: float = DEFAULT_ETA
    alpha_max: float = DEFAULT_ALPHA_MAX
    rank: int = DEFAULT_RANK
    q: float = DEFAULT_Q
    trust_region_path: Optional[str] = None
    train_dataset: Optional[list] = None

    @classmethod
    def from_hparams(cls, hparams_name_or_path: str):
        if ".yaml" not in hparams_name_or_path:
            hparams_name_or_path = hparams_name_or_path + ".yaml"

        with open(hparams_name_or_path, "r") as stream:
            config = yaml.safe_load(stream)
            config = super().construct_float_from_scientific_notation(config)

        assert (config and config["alg_name"] == "gate_steer") or print(
            f"ApplyGateSteerHyperParams can not load from {hparams_name_or_path}, "
            f'alg_name is {config["alg_name"]} '
        )
        return cls(**config)
