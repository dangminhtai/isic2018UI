import base64
from io import BytesIO
from pathlib import Path
import os

import gradio as gr
import torch

from src.inference import GROUPS, discover, load_model, read_metadata, segment, prepare_gpu, segment_on_gpu
from src.model_download import ensure_deeplab_checkpoint
from src.research_ui import mount


ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "model"))
TITLE = "Phân đoạn tổn thương da"
EMPTY_STATUS = "Tải ảnh, chọn mô hình rồi bấm **Chạy phân đoạn**."


def model_choices():
    return [
        ({'UNet_EfficientNetB3': 'UNet', 'DeepLabV3Plus_ResNet50': 'DepLabV3+'}.get(
            key.split('/')[0], f"{GROUPS.get(key.split('/')[0], path.parent.name)} · {path.name}"), key)
        for key, path in discover(MODEL_DIR).items()
    ]


def rescan(current):
    choices = model_choices()
    keys = [key for _, key in choices]
    selected = current if current in keys else (keys[0] if keys else None)
    notice = f"Đã nhận {len(keys)} model." if keys else "Chưa thấy model trong thư mục model."
    return gr.update(choices=choices, value=selected), notice


def model_settings(key):
    path = discover(MODEL_DIR).get(key)
    metadata = read_metadata(path) if path else {}
    threshold = float(metadata.get('threshold', metadata.get('selected_threshold', .5)))
    if not 0 <= threshold <= 1:
        raise ValueError('Ngưỡng trong config phải nằm trong khoảng từ 0 đến 1.')
    gpu_ready = torch.cuda.is_available() and metadata.get('backend') not in {
        'x86', 'fbgemm', 'qnnpack', 'onednn'
    }
    return threshold, gpu_ready


def configure_model(key, current_device):
    threshold, gpu_ready = model_settings(key)
    selected = current_device if current_device == 'cpu' or gpu_ready else 'cpu'
    return (threshold, selected,
            gr.update(variant='primary' if selected == 'cpu' else 'secondary'),
            gr.update(variant='primary' if selected == 'cuda' else 'secondary', interactive=gpu_ready))


def select_cpu():
    return 'cpu', gr.update(variant='primary'), gr.update(variant='secondary')


def select_gpu(key):
    if not model_settings(key)[1]:
        return 'cpu', gr.update(variant='primary'), gr.update(variant='secondary', interactive=False)
    prepare_gpu(discover(MODEL_DIR)[key])
    return 'cuda', gr.update(variant='secondary'), gr.update(variant='primary')


def status_for(image, key):
    if image is None or not key:
        return EMPTY_STATUS
    return "Ảnh và mô hình đã sẵn sàng."


def clear_result(image, key):
    return None, None, status_for(image, key), ""


def predict(image, key, device='cpu', threshold=None):
    if image is None:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    if not key:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    if image.width * image.height > 20_000_000:
        raise gr.Error("Ảnh quá lớn. Hãy giảm độ phân giải xuống tối đa 20 megapixel.")
    path = discover(MODEL_DIR).get(key)
    if path is None:
        raise gr.Error("Hãy thêm model vào thư mục và bấm Quét lại.")
    try:
        if device == 'cuda':
            model, result = segment_on_gpu(image, path, threshold)
            original, overlay, mask, elapsed_ms = result
        else:
            model = load_model(path, device)
            original, overlay, mask, elapsed_ms = segment(image, model, threshold)
    except Exception as exc:
        print(f"{path.name}: {type(exc).__name__}: {exc}", flush=True)
        if isinstance(exc, ValueError):
            raise gr.Error(str(exc)) from exc
        if "Weights only load failed" in str(exc):
            raise gr.Error("Checkpoint chứa kiểu dữ liệu chưa hỗ trợ. Hãy lưu state_dict hoặc export TorchScript.") from exc
        raise gr.Error("Không chạy được model. Kiểm tra định dạng, thiết bị CPU/CUDA và log server.") from exc

    buffer = BytesIO()
    mask.save(buffer, format="PNG")
    png = base64.b64encode(buffer.getvalue()).decode("ascii")
    link = f'<a class="mask-download" href="data:image/png;base64,{png}" download="mask.png">Tải mask PNG</a>'
    threshold = f"{model.threshold if threshold is None else threshold:.3f}".rstrip("0").rstrip(".").replace(".", ",")
    device = 'GPU' if model.device.type == 'cuda' else 'CPU'
    status = (f"**{elapsed_ms:,.0f} ms** · {device} · "
              f"**{path.stat().st_size / 1_000_000:.1f} MB** file model · Ngưỡng **{threshold}**")
    return (original, overlay), mask, status, link


ensure_deeplab_checkpoint(MODEL_DIR)
choices = model_choices()
initial_key = choices[0][1] if choices else None
initial_threshold, gpu_ready = model_settings(initial_key)
with gr.Blocks(title=TITLE, analytics_enabled=False, delete_cache=(900, 1800)) as demo:
    gr.HTML(
        '<header class="app-header"><div><span class="app-mark" aria-hidden="true"></span>'
        '<h1>Phân đoạn tổn thương da</h1></div></header>',
        elem_id="app-header",
    )
    with gr.Tabs(elem_id='research-tabs', overflow_behavior='wrap'):
        with gr.Tab('Ảnh đơn'):
            with gr.Column(elem_id="workspace"):
                gr.HTML('<p class="project-label">DEMO NGHIÊN CỨU <span>·</span> ISIC 2018</p>')
                with gr.Row(elem_id="work-grid"):
                    with gr.Column(scale=4, min_width=295, elem_classes=["work-card"]):
                        gr.Markdown("## Ảnh đầu vào")
                        image = gr.Image(
                            sources=["upload"], type="pil", image_mode="RGB", format="png",
                            label="Tải ảnh JPG hoặc PNG", height=318, buttons=["fullscreen"],
                            elem_id="source-image",
                        )
                        model = gr.Dropdown(choices=choices, value=initial_key,
                                            label="Mô hình", interactive=True)
                        with gr.Row(elem_classes=["scan-row"]):
                            refresh = gr.Button("Quét lại", size="sm")
                            model_status = gr.Markdown(f"Đã nhận {len(choices)} model." if choices
                                                       else "Thêm file model vào thư mục model hoặc thư mục con.")
                        device = gr.State('cpu')
                        with gr.Row(elem_id='device-controls'):
                            cpu = gr.Button('CPU', variant='primary', size='sm')
                            gpu = gr.Button('GPU', variant='secondary', size='sm', interactive=gpu_ready)
                        threshold = gr.Slider(0, 1, value=initial_threshold, step=.01, precision=2,
                                              label='Ngưỡng phân đoạn', interactive=True, elem_id='threshold-control')
                        run = gr.Button("Chạy phân đoạn", variant="primary", elem_id="run-button")
                    with gr.Column(scale=7, min_width=345, elem_classes=["work-card"]):
                        gr.Markdown("## Kết quả phân đoạn")
                        with gr.Tab("Ảnh phủ mask"):
                            comparison = gr.ImageSlider(label="Trái: ảnh gốc  ·  Phải: ảnh phủ mask",
                                                        height=400, format="png", interactive=False)
                        with gr.Tab("Mask nhị phân"):
                            binary = gr.Image(label="Mask nhị phân", height=400, format="png", interactive=False)
                        with gr.Row(elem_classes=["result-row"]):
                            stats = gr.Markdown(EMPTY_STATUS, elem_id="result-status")
                            download = gr.HTML(elem_id="mask-download-slot")
                gr.HTML('<p class="research-note">Dùng cho nghiên cứu và minh họa. Không dùng để chẩn đoán bệnh.</p>')
            results = [comparison, binary, stats, download]
            run.click(predict, [image, model, device, threshold], results, concurrency_limit=1)
            image.input(clear_result, [image, model], results, queue=False)
            model.input(clear_result, [image, model], results, queue=False)
            model.change(configure_model, [model, device], [threshold, device, cpu, gpu], queue=False)
            cpu.click(select_cpu, outputs=[device, cpu, gpu], queue=False).then(
                clear_result, [image, model], results, queue=False)
            gpu.click(select_gpu, model, [device, cpu, gpu], concurrency_limit=1).then(
                clear_result, [image, model], results, queue=False)
            threshold.input(clear_result, [image, model], results, queue=False)
            refresh.click(rescan, model, [model, model_status], queue=False)
            demo.load(rescan, model, [model, model_status], queue=False)
        mount(MODEL_DIR, choices)

if __name__ == "__main__":
    torch.set_num_threads(max(1, int(os.environ.get("TORCH_THREADS", "2"))))
    demo.queue(max_size=16).launch(
        css=(ROOT / "style.css").read_text(encoding="utf-8"),
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate", font=["Inter", "system-ui", "sans-serif"]),
        max_file_size="15mb", share=False, show_error=False,
    )
