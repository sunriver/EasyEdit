from ..caa.generate_caa_vectors import generate_caa_vectors
from .generate_gate_steer_hparam import GateSteerHyperParams


def generate_gate_steer_vectors(
    hparams: GateSteerHyperParams, dataset, model=None, dataset_name=None
):
    """Reuse CAA DiffMean extraction. Vectors stay under ``caa_vector/``."""
    return generate_caa_vectors(hparams, dataset, model=model, dataset_name=dataset_name)
