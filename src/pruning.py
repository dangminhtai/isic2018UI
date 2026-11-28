import torch
from torch import nn
from torchvision.models.efficientnet import MBConv

from .low_rank import set_submodule


def keep_l1(weight, ratio):
    count = max(1, round(len(weight) * (1 - ratio)))
    return weight.float().flatten(1).abs().mean(1).argsort(descending=True)[:count].sort().values


@torch.no_grad()
def slice_conv(conv, take_in=None, take_out=None):
    if isinstance(conv, nn.Sequential):
        return nn.Sequential(slice_conv(conv[0], take_in=take_in),
                             slice_conv(conv[1], take_out=take_out))
    depthwise = conv.groups == conv.in_channels == conv.out_channels and conv.groups != 1
    ic = conv.in_channels if take_in is None else len(take_in)
    oc = conv.out_channels if take_out is None else len(take_out)
    if depthwise and (take_in is None or take_out is None or not torch.equal(take_in, take_out)):
        raise ValueError(
            'Depthwise yêu cầu cùng tập channel đầu vào và đầu ra.')
    new = nn.Conv2d(ic, oc, conv.kernel_size, conv.stride, conv.padding, conv.dilation,
                    ic if depthwise else 1, conv.bias is not None, conv.padding_mode).to(conv.weight)
    weight = conv.weight if take_out is None else conv.weight[take_out]
    new.weight.copy_(
        weight if take_in is None or depthwise else weight[:, take_in])
    if conv.bias is not None:
        new.bias.copy_(conv.bias if take_out is None else conv.bias[take_out])
    return new


@torch.no_grad()
def slice_bn(bn, keep):
    new = nn.BatchNorm2d(len(keep), eps=bn.eps,
                         momentum=bn.momentum).to(bn.weight)
    for name in ('weight', 'bias', 'running_mean', 'running_var'):
        getattr(new, name).copy_(getattr(bn, name)[keep])
    new.num_batches_tracked.copy_(bn.num_batches_tracked)
    return new


def last_conv(conv):
    return conv[-1] if isinstance(conv, nn.Sequential) else conv


@torch.no_grad()
def apply(model, ratio):
    records = []
    for name, layer in list(model.encoder.features.named_modules()):
        if not isinstance(layer, MBConv) or len(layer.block) != 4:
            continue
        expand, depth, se, project = layer.block
        keep = keep_l1(depth[0].weight, ratio)
        squeeze = keep_l1(last_conv(se.fc1).weight, ratio)
        records.append({'layer': f'encoder.features.{name}', 'before': depth[0].out_channels,
                        'after': len(keep), 'se_before': se.fc2.in_channels, 'se_after': len(squeeze),
                        'indices': keep.tolist(), 'se_indices': squeeze.tolist()})
        expand[0] = slice_conv(expand[0], take_out=keep)
        expand[1] = slice_bn(expand[1], keep)
        depth[0] = slice_conv(depth[0], keep, keep)
        depth[1] = slice_bn(depth[1], keep)
        se.fc1 = slice_conv(se.fc1, keep, squeeze)
        se.fc2 = slice_conv(se.fc2, squeeze, keep)
        project[0] = slice_conv(project[0], take_in=keep)

    for name in ('center', 'up4.conv', 'up3.conv', 'up2.conv', 'up1.conv'):
        block = model.get_submodule(name)
        a, b = block
        keep = keep_l1(last_conv(a[0]).weight, ratio)
        records.append({'layer': name, 'before': a[1].num_features, 'after': len(keep),
                        'indices': keep.tolist()})
        a[0] = slice_conv(a[0], take_out=keep)
        a[1] = slice_bn(a[1], keep)
        b[0] = slice_conv(b[0], take_in=keep)
    return records
