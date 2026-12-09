from . import low_rank, pruning, weight_sharing
from .models import EfficientNetB0UNet, EfficientNetB3UNet


def build(arch='b3', recipe=(), pretrained=False, **kwargs):
    if arch == 'deeplabv3plus_r50':
        if recipe:
            raise ValueError('DeepLabV3+ không hỗ trợ recipe nén của EfficientNet U-Net.')
        # Import lazily so pre-existing TorchScript/EfficientNet models stay independent.
        import segmentation_models_pytorch as smp
        allowed = {'encoder_output_stride', 'decoder_atrous_rates'}
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(f'Unsupported DeepLabV3+ settings: {sorted(unknown)}')
        return smp.DeepLabV3Plus(
            encoder_name='resnet50',
            encoder_weights=None,  # checkpoint provides all trained parameters
            in_channels=3,
            classes=1,
            activation=None,  # logits -> sigmoid in segment()
            encoder_output_stride=int(kwargs.get('encoder_output_stride', 16)),
            decoder_atrous_rates=tuple(kwargs.get('decoder_atrous_rates', (12, 24, 36))),
        )
    if kwargs:
        raise ValueError(f'Unexpected architecture settings: {sorted(kwargs)}')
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
