from .apply_vanilla_hparam import ApplyVanillaHyperParams


def apply_vanilla(hparams: ApplyVanillaHyperParams, pipeline=None):
    from ...models.get_model import get_model
    if pipeline is None:
        model, _ = get_model(hparams)
    else:
        model = pipeline

    print('Apply vanilla generation to model: {}'.format(hparams.model_name_or_path))
    model.reset_all()
    return model
