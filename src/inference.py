from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import json
import zipfile

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from .architecture import build
from .preprocessing import adaptive_preprocess


GROUPS = {'origin': 'Model gốc', 'optimize': 'Model tối ưu'}
EXTENSIONS = {'.pt', '.pth', '.ts', '.torchscript'}
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


def discover(root):
    root = Path(root)
    return {
        f'{group}/{path.name}': path
        for group in GROUPS
        for path in sorted((root / group).glob('*'))
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    }


def metadata_path(path):
    sidecar = path.with_suffix('.json')
    if sidecar.is_file():
        return sidecar
    result = path.parent / 'result.json'
    return result if result.is_file() and path.stem == 'inference' else None


def fingerprint(path):
    info = path.stat()
    return info.st_mtime_ns, info.st_size


def load_model(path):
    info = metadata_path(path)
    return _load_model(path, fingerprint(path), info, fingerprint(info) if info else None)


def torchscript_file(path):
    if path.suffix.lower() in {'.ts', '.torchscript'}:
        return True
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return any(name.endswith('/constants.pkl') for name in archive.namelist())


def checkpoint_weights(path):
    # The original Colab checkpoint includes NumPy's RNG state and its uint32 array.
    reconstruct = np._core.multiarray._reconstruct
    allowed = [
        reconstruct, (reconstruct, 'numpy.core.multiarray._reconstruct'),
        np.ndarray, np.dtype, np.dtypes.UInt32DType,
    ]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(state, Mapping):
        raise ValueError('File phải chứa state_dict hoặc checkpoint có trường model.')
    for key in ('model', 'state_dict', 'model_state_dict'):
        weights = state.get(key)
        if isinstance(weights, Mapping):
            break
    else:
        weights = state
    if not all(isinstance(key, str) and isinstance(value, torch.Tensor)
               for key, value in weights.items()) or not weights:
        raise ValueError('Không tìm thấy state_dict tensor trong checkpoint.')
    if all(key.startswith('module.') for key in weights):
        weights = {key[7:]: value for key, value in weights.items()}
    return weights, state


@dataclass(frozen=True)
class Model:
    network: torch.nn.Module
    image_size: int
    threshold: float
    preprocess: str
    dtype: torch.dtype
    output: str


@lru_cache(maxsize=2)
def _load_model(path, file_version, sidecar, sidecar_version):
    metadata = json.loads(sidecar.read_text(encoding='utf-8')) if sidecar else {}
    if not isinstance(metadata, dict):
        raise ValueError('Metadata JSON phải là object.')
    scripted = torchscript_file(path)
    config = {}
    if scripted:
        engine = metadata.get('backend')
        if engine in {'x86', 'fbgemm', 'qnnpack', 'onednn'}:
            if engine not in torch.backends.quantized.supported_engines:
                raise ValueError(f'CPU hiện tại thiếu backend {engine}.')
            torch.backends.quantized.engine = engine
        model = torch.jit.load(str(path), map_location='cpu')
    else:
        weights, state = checkpoint_weights(path)
        config = state.get('config', {})
        if not isinstance(config, Mapping):
            config = {}
        arch = metadata.get('arch', state.get('arch', config.get('arch', 'b3')))
        arch = {'EfficientNetB3UNet': 'b3', 'EfficientNetB0UNet': 'b0'}.get(arch, arch)
        if arch not in {'b3', 'b0'}:
            raise ValueError(f'Chưa hỗ trợ kiến trúc {arch}. Hãy export TorchScript.')
        recipe = metadata.get('recipe', state.get('recipe', []))
        model = build(arch, recipe)
        try:
            model.load_state_dict(weights, strict=True)
        except RuntimeError as exc:
            raise ValueError(
                'Checkpoint có kiến trúc khác. Dùng metadata arch/recipe nếu được hỗ trợ, '
                'hoặc export TorchScript từ notebook tạo model.'
            ) from exc
    image_size = int(metadata.get('image_size', config.get('image_size', 256)))
    threshold = float(metadata.get('threshold', metadata.get('selected_threshold', .5)))
    preprocess = metadata.get('preprocess', 'adaptive')
    output = metadata.get('output', 'logits')
    if not 32 <= image_size <= 1024 or not 0 < threshold < 1:
        raise ValueError('Kiểm tra image_size hoặc threshold trong metadata.')
    if preprocess not in {'adaptive', 'imagenet'} or output not in {'logits', 'probabilities'}:
        raise ValueError('Giá trị preprocess hoặc output trong metadata chưa được hỗ trợ.')
    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)
    if not scripted:
        dtype = torch.float32
        model.float()
    return Model(model.eval(), image_size, threshold, preprocess, dtype, output)


def prepare_image(rgb, size, preprocess):
    mode = cv2.INTER_AREA if rgb.shape[0] > size else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (size, size), interpolation=mode)
    if preprocess == 'adaptive':
        resized = adaptive_preprocess(resized)
    normalized = (resized.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1))).unsqueeze(0)


@torch.inference_mode()
def segment(image, model):
    original = ImageOps.exif_transpose(image).convert('RGB')
    rgb = np.asarray(original)
    x = prepare_image(rgb, model.image_size, model.preprocess).to(dtype=model.dtype)
    start = perf_counter()
    output = model.network(x)
    elapsed_ms = (perf_counter() - start) * 1000
    if isinstance(output, Mapping):
        output = output.get('out', output.get('logits'))
    if not isinstance(output, torch.Tensor) or output.ndim != 4 or output.shape[:2] != (1, 1):
        raise ValueError('Model phải trả về một kênh mask với shape [1, 1, H, W].')
    if not torch.isfinite(output).all():
        raise ValueError('Model trả về giá trị NaN hoặc Inf.')
    probs = output.float().sigmoid() if model.output == 'logits' else output.float()
    mask = (probs[0, 0].numpy() >= model.threshold).astype(np.uint8) * 255
    mask = cv2.resize(mask, original.size, interpolation=cv2.INTER_NEAREST)
    selected = mask > 0
    overlay = rgb.copy()
    overlay[selected] = (.58 * rgb[selected] + .42 * np.array([21, 193, 171])).round().astype(np.uint8)
    outline = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    overlay[outline > 0] = [21, 237, 219]
    return original, Image.fromarray(overlay), Image.fromarray(mask), elapsed_ms
