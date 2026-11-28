import torch
from torch import nn
from torch.nn.utils import parametrize
from .progress import progress as tqdm


def candidates(model, group):
    decoder = [f'{stage}.conv.0.0' for stage in ('up4', 'up3', 'up2', 'up1')]
    names = {
        'center': ['center.0.0'],
        'decoder': decoder,
        'encoder': [name for name, m in model.encoder.named_modules()
                    if isinstance(m, nn.Conv2d) and m.groups == 1
                    and m.kernel_size == (1, 1) and min(m.in_channels, m.out_channels) >= 128],
    }
    names['encoder'] = [f'encoder.{name}' for name in names['encoder']]
    return sum((names[key] for key in names), []) if group == 'all' else names[group]


def set_submodule(model, name, value):
    parent, _, child = name.rpartition('.')
    setattr(model.get_submodule(parent), child, value)


def factor(conv, rank, initialize=True):
    first = nn.Conv2d(conv.in_channels, rank, 1, bias=False).to(conv.weight)
    second = nn.Conv2d(rank, conv.out_channels, conv.kernel_size, conv.stride,
                       conv.padding, conv.dilation, bias=conv.bias is not None,
                       padding_mode=conv.padding_mode).to(conv.weight)
    error = None
    if initialize:
        with torch.no_grad():
            matrix = conv.weight.float().permute(0, 2, 3, 1).reshape(-1, conv.in_channels)
            # Randomized SVD operates on the actual pretrained kernel.
            u, s, v = torch.svd_lowrank(matrix, q=min(rank + 8, min(matrix.shape)), niter=4)
            left = u[:, :rank] * s[:rank]
            right = v[:, :rank].T
            first.weight.copy_(right.reshape_as(first.weight))
            second.weight.copy_(left.reshape(conv.out_channels, *conv.kernel_size, rank)
                                .permute(0, 3, 1, 2))
            if conv.bias is not None:
                second.bias.copy_(conv.bias)
            error = ((matrix - left @ right).norm() / matrix.norm().clamp_min(1e-12)).item()
    return nn.Sequential(first, second), error


def apply(model, group, value, initialize=True):
    records = []
    names = candidates(model, group)
    for name in tqdm(names, desc=f'SVD {group}', unit='layer', mininterval=3,
                     leave=False, disable=not initialize):
        conv = model.get_submodule(name)
        if not isinstance(conv, nn.Conv2d) or conv.groups != 1 or parametrize.is_parametrized(conv):
            continue
        output_kernel = conv.out_channels * conv.kernel_size[0] * conv.kernel_size[1]
        full = min(conv.in_channels, output_kernel)
        rank = max(1, int(full * value)) if value < 1 else int(value)
        before = conv.in_channels * output_kernel
        after = rank * (conv.in_channels + output_kernel)
        if rank >= full or after >= before:
            continue
        replacement, error = factor(conv, rank, initialize)
        set_submodule(model, name, replacement)
        records.append({'layer': name, 'rank': rank, 'relative_frobenius_error': error,
                        'weights_before': before, 'weights_after': after})
    return records
