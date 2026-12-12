from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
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


GROUPS = {'origin': 'Model gốc', 'optimize': 'Model tối ưu', 'DeepLabV3Plus_ResNet50': 'DeepLabV3+ ResNet50 (B1b)'}
EXTENSIONS = {'.pt', '.pth', '.ts', '.torchscript'}
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)
GPU_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix='isic-gpu')


def prepare_gpu(path):
    return GPU_WORKER.submit(load_model, path, 'cuda').result()


def discover(root):
    root = Path(root)
    return {
        path.relative_to(root).as_posix(): path
        for path in sorted(root.rglob('*'))
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    }


def metadata_path(path):
    sidecar = path.with_suffix('.json')
    if sidecar.is_file():
        return sidecar
    config = path.parent / 'config.json'
    if config.is_file():
        return config
    result = path.parent / 'result.json'
    return result if path.stem == 'inference' and result.is_file() else None


def read_metadata(path):
    info = metadata_path(path)
    metadata = json.loads(info.read_text(encoding='utf-8')) if info else {}
    if not isinstance(metadata, dict):
        raise ValueError('Metadata JSON phải là object.')
    return metadata


def fingerprint(path):
    info = path.stat()
    return info.st_mtime_ns, info.st_size


def load_model(path, device='auto'):
    if device not in {'auto', 'cpu', 'cuda'}:
        raise ValueError('Thiết bị phải là CPU hoặc GPU.')
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('GPU chưa sẵn sàng.')
    info = metadata_path(path)
    return _load_model(path, fingerprint(path), info, fingerprint(info) if info else None, device)


def torchscript_file(path):
    if path.suffix.lower() in {'.ts', '.torchscript'}:
        return True
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return any(name.endswith('/constants.pkl') for name in archive.namelist())


def checkpoint_weights(path):
    if path.parent.name == 'DeepLabV3Plus_ResNet50':
        from .model_download import _checksum, EXPECTED_SHA256
        if _checksum(path) != EXPECTED_SHA256:
            raise ValueError('DeepLab checkpoint không khớp SHA-256 đã xác nhận.')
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
    device: torch.device


@lru_cache(maxsize=2)
def _load_model(path, file_version, sidecar, sidecar_version, requested_device):
    metadata = json.loads(sidecar.read_text(encoding='utf-8')) if sidecar else {}
    if not isinstance(metadata, dict):
        raise ValueError('Metadata JSON phải là object.')
    scripted = torchscript_file(path)
    config = {}
    cpu_only = False
    if scripted:
        engine = metadata.get('backend')
        if engine in {'x86', 'fbgemm', 'qnnpack', 'onednn'}:
            cpu_only = True
            if engine not in torch.backends.quantized.supported_engines:
                raise ValueError(f'CPU hiện tại thiếu backend {engine}.')
            torch.backends.quantized.engine = engine
        model = torch.jit.load(str(path), map_location='cpu')
        cpu_only = cpu_only or any(
            name.startswith('quantized::') for name in torch.jit.export_opnames(model)
        )
    else:
        weights, state = checkpoint_weights(path)
        config = state.get('config', {})
        if not isinstance(config, Mapping):
            config = {}
        arch = metadata.get('arch', state.get('arch', config.get('arch', 'b3')))
        arch = {'EfficientNetB3UNet': 'b3', 'EfficientNetB0UNet': 'b0'}.get(arch, arch)
        if arch not in {'b3', 'b0', 'deeplabv3plus_r50'}:
            raise ValueError(f'Chưa hỗ trợ kiến trúc {arch}. Hãy export TorchScript.')
        recipe = metadata.get('recipe', state.get('recipe', []))
        extra = {}
        if arch == 'deeplabv3plus_r50':
            extra = {
                'encoder_output_stride': metadata.get('encoder_output_stride', 16),
                'decoder_atrous_rates': metadata.get('decoder_atrous_rates', [12, 24, 36]),
            }
        model = build(arch, recipe, **extra)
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
    if not 32 <= image_size <= 1024 or not 0 <= threshold <= 1:
        raise ValueError('Kiểm tra image_size hoặc threshold trong metadata.')
    if preprocess not in {'adaptive', 'imagenet'} or output not in {'logits', 'probabilities'}:
        raise ValueError('Giá trị preprocess hoặc output trong metadata chưa được hỗ trợ.')
    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)
    if requested_device == 'cuda' and cpu_only:
        raise ValueError('Model này chỉ hỗ trợ CPU.')
    use_cuda = requested_device != 'cpu' and torch.cuda.is_available() and not cpu_only
    device = torch.device('cuda:0' if use_cuda else 'cpu')
    # Preserve FP16 on CUDA; CPU uses FP32 to avoid slow FP16 execution.
    if not scripted or (device.type == 'cpu' and dtype == torch.float16):
        dtype = torch.float32
        model.float()
    model.to(device)
    model.eval()
    if device.type == 'cuda':
        with torch.inference_mode():
            sample = torch.zeros(1, 3, image_size, image_size, device=device, dtype=dtype)
            for _ in range(3):
                model(sample)
            torch.cuda.synchronize(device)
    return Model(model.eval(), image_size, threshold, preprocess, dtype, output, device)


def segment_on_gpu(image, path, threshold=None):
    def run():
        model = load_model(path, 'cuda')
        return model, segment(image, model, threshold)
    return GPU_WORKER.submit(run).result()


def prepare_image(rgb, size, preprocess):
    mode = cv2.INTER_AREA if rgb.shape[0] > size else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (size, size), interpolation=mode)
    if preprocess == 'adaptive':
        resized = adaptive_preprocess(resized)
    normalized = (resized.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1))).unsqueeze(0)


@torch.inference_mode()
def segment(image, model, threshold=None, return_probability=False):
    threshold = model.threshold if threshold is None else float(threshold)
    if not 0 <= threshold <= 1:
        raise ValueError('Ngưỡng phải nằm trong khoảng từ 0 đến 1.')
    original = ImageOps.exif_transpose(image).convert('RGB')
    rgb = np.asarray(original)
    x = prepare_image(rgb, model.image_size, model.preprocess).to(device=model.device, dtype=model.dtype)
    if model.device.type == 'cuda':
        torch.cuda.synchronize(model.device)
    start = perf_counter()
    output = model.network(x)
    if model.device.type == 'cuda':
        torch.cuda.synchronize(model.device)
    elapsed_ms = (perf_counter() - start) * 1000
    if isinstance(output, Mapping):
        output = output.get('out', output.get('logits'))
    if not isinstance(output, torch.Tensor) or output.ndim != 4 or output.shape[:2] != (1, 1):
        raise ValueError('Model phải trả về một kênh mask với shape [1, 1, H, W].')
    if not torch.isfinite(output).all():
        raise ValueError('Model trả về giá trị NaN hoặc Inf.')
    probs = output.float().sigmoid() if model.output == 'logits' else output.float()
    probability = probs[0, 0].cpu().numpy()
    mask = (probability >= threshold).astype(np.uint8) * 255
    mask = cv2.resize(mask, original.size, interpolation=cv2.INTER_NEAREST)
    selected = mask > 0
    overlay = rgb.copy()
    overlay[selected] = (.58 * rgb[selected] + .42 * np.array([21, 193, 171])).round().astype(np.uint8)
    outline = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    overlay[outline > 0] = [21, 237, 219]
    result = original, Image.fromarray(overlay), Image.fromarray(mask), elapsed_ms
    if return_probability:
        return (*result, probability)
    return result
