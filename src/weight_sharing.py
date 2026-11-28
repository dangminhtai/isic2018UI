import copy

import torch
from torch import nn


STAGES = ('up4', 'up3', 'up2', 'up1')


@torch.no_grad()
def apply(model, width=32, tied=True):
    kernels = [model.get_submodule(f'{stage}.conv.1.0') for stage in STAGES]
    width = min(width, *(min(m.in_channels, m.out_channels) for m in kernels))
    core = nn.Conv2d(width, width, 3, padding=1, bias=False).to(kernels[0].weight)
    core.weight.copy_(torch.stack([m.weight[:width, :width] for m in kernels]).mean(0))
    for stage, old in zip(STAGES, kernels, strict=True):
        project = nn.Conv2d(old.in_channels, width, 1, bias=False).to(old.weight)
        restore = nn.Conv2d(width, old.out_channels, 1, bias=False).to(old.weight)
        project.weight.zero_()
        restore.weight.zero_()
        idx = torch.arange(width, device=old.weight.device)
        project.weight[idx, idx, 0, 0] = 1
        restore.weight[idx, idx, 0, 0] = 1
        model.get_submodule(f'{stage}.conv.1')[0] = nn.Sequential(
            project, core if tied else copy.deepcopy(core), restore)
    weights = [model.get_submodule(f'{s}.conv.1.0.1').weight for s in STAGES]
    unique = len({id(w) for w in weights})
    if unique != (1 if tied else len(STAGES)):
        raise AssertionError('Identity của shared Parameter không hợp lệ.')
    return {'shared_width': width, 'unique_kernels': unique, 'decoder_calls': len(STAGES)}
