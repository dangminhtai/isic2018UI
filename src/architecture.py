from . import low_rank, pruning, weight_sharing
from .models import EfficientNetB0UNet, EfficientNetB3UNet


def build(arch='b3', recipe=(), pretrained=False):
    model = {'b3': EfficientNetB3UNet, 'b0': EfficientNetB0UNet}[arch](pretrained)
    for step in recipe:
        transform(model, step, initialize=False)
    return model


def transform(model, step, initialize=True):
    options = {key: value for key, value in step.items() if key != 'method'}
    method = step['method']
    if method == 'low_rank':
        return low_rank.apply(model, **options, initialize=initialize)
    if method == 'prune':
        return pruning.apply(model, **options)
    if method == 'share':
        return weight_sharing.apply(model, **options)
    raise ValueError(f'Unknown transform {method}')
