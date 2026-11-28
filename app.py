import base64
from io import BytesIO
from pathlib import Path
import os

import gradio as gr
import torch

from src.inference import GROUPS, discover, load_model, segment


ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "model"))
TITLE = "Phân đoạn tổn thương da"
EMPTY_STATUS = "Tải ảnh, chọn mô hình rồi bấm **Chạy phân đoạn**."


def model_choices():
    return [
        (f"{GROUPS[key.split('/')[0]]} · {path.name}", key)
        for key, path in discover(MODEL_DIR).items()
    ]


def rescan(current):
    choices = model_choices()
    keys = [key for _, key in choices]
    selected = current if current in keys else (keys[0] if keys else None)
    notice = f"Đã nhận {len(keys)} model." if keys else "Chưa thấy model trong hai thư mục."
    return gr.update(choices=choices, value=selected), notice


def status_for(image, key):
    if image is None or not key:
        return EMPTY_STATUS
    return "Ảnh và mô hình đã sẵn sàng."


def clear_result(image, key):
    return None, None, status_for(image, key), ""


def predict(image, key):
    if image is None:
        raise gr.Error("Mày cần tải một ảnh trước.")
    if image.width * image.height > 20_000_000:
        raise gr.Error("Ảnh quá lớn. Hãy giảm độ phân giải xuống tối đa 20 megapixel.")
    path = discover(MODEL_DIR).get(key)
    if path is None:
        raise gr.Error("Hãy thêm model vào thư mục và bấm Quét lại.")
    try:
        model = load_model(path)
        original, overlay, mask, elapsed_ms = segment(image, model)
    except Exception as exc:
        print(f"{path.name}: {type(exc).__name__}: {exc}", flush=True)
        if isinstance(exc, ValueError):
            raise gr.Error(str(exc)) from exc
        if "Weights only load failed" in str(exc):
            raise gr.Error("Checkpoint chứa kiểu dữ liệu chưa hỗ trợ. Hãy lưu state_dict hoặc export TorchScript.") from exc
        raise gr.Error("Không chạy được model. Kiểm tra định dạng, backend CPU và log server.") from exc

    buffer = BytesIO()
    mask.save(buffer, format="PNG")
    png = base64.b64encode(buffer.getvalue()).decode("ascii")
    link = f'<a class="mask-download" href="data:image/png;base64,{png}" download="mask.png">Tải mask PNG</a>'
    threshold = f"{model.threshold:.3f}".rstrip("0").rstrip(".").replace(".", ",")
    status = (f"**{elapsed_ms:,.0f} ms** inference CPU · "
              f"**{path.stat().st_size / 1_000_000:.1f} MB** file model · Ngưỡng **{threshold}**")
    return (original, overlay), mask, status, link


choices = model_choices()
with gr.Blocks(title=TITLE, analytics_enabled=False, delete_cache=(900, 1800)) as demo:
    gr.HTML(
        '<header class="app-header"><div><span class="app-mark" aria-hidden="true"></span>'
        '<h1>Phân đoạn tổn thương da</h1></div></header>',
        elem_id="app-header",
    )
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
                model = gr.Dropdown(choices=choices, value=choices[0][1] if choices else None,
                                    label="Mô hình", interactive=True)
                with gr.Row(elem_classes=["scan-row"]):
                    refresh = gr.Button("Quét lại", size="sm")
                    model_status = gr.Markdown(f"Đã nhận {len(choices)} model." if choices
                                               else "Thêm file vào model/origin hoặc model/optimize.")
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
        gr.HTML('<p class="research-note">Dùng cho nghiên cứu và minh họa.</p>')
    results = [comparison, binary, stats, download]
    run.click(predict, [image, model], results, concurrency_limit=1)
    image.input(clear_result, [image, model], results, queue=False)
    model.input(clear_result, [image, model], results, queue=False)
    refresh.click(rescan, model, [model, model_status], queue=False)
    demo.load(rescan, model, [model, model_status], queue=False)

if __name__ == "__main__":
    torch.set_num_threads(max(1, int(os.environ.get("TORCH_THREADS", "2"))))
    demo.queue(max_size=16).launch(
        css=(ROOT / "style.css").read_text(encoding="utf-8"),
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate", font=["Inter", "system-ui", "sans-serif"]),
        max_file_size="15mb", share=False, show_error=False,
    )
