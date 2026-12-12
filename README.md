---
title: Phân đoạn tổn thương da
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
---

# Demo phân đoạn tổn thương da

## Research Toolkit — nhánh phát triển

App có thêm So sánh & Ground truth, Batch & Dataset, Benchmark, Phân tích model và Experiment dashboard. Không có tab Design system. Cài lại `requirements.txt` bằng Python của app rồi mở `run.bat`.

Ground truth phải một kênh 0/1 hoặc 0/255 cùng kích thước ảnh. Hai mask rỗng: Dice/IoU=1; tỷ số có mẫu số bằng 0 là null. Boundary IoU dùng dải trong biên 2px, HD95 là khoảng cách Euclidean pixel; null nếu chỉ một mask rỗng. Probability nội suy để xem, threshold áp dụng ở lưới model rồi resize mask nearest-neighbor.

Batch nhận tối đa 500 ảnh và 500 MB sau giải nén; mỗi ảnh tối đa 20 megapixel. Ghép ID ISIC hoặc tên bỏ hậu tố `_segmentation`. ID trùng được báo lỗi, thiếu nhãn không tính metric; lỗi vẫn có trong báo cáo. Hủy giữ kết quả đã hoàn tất. Threshold sweep chỉ dành cho validation.

Artifact và lịch sử lưu local ở `~/.isic2018ui/runs` (đổi bằng `ISIC_RUN_DIR`), không nằm trong Git. Có thể xóa run đã xuất để giải phóng đĩa; chưa tự dọn để tránh mất experiment. Chỉ dùng local, chưa có phân quyền đa người dùng. PDF có bảng/cấu hình/biểu đồ và ảnh nếu có; dùng ASCII escape cho Unicode chưa có font. CSV/JSON giữ Unicode.

Benchmark batch=1, forward tách khỏi segment wall time (chưa gồm upload/render). RSS là snapshot, VRAM peak allocated; FLOPs profiler chỉ toán tử hỗ trợ, MACs xấp xỉ FLOPs/2. Không so sánh các điều kiện khác nhau như cùng điều kiện.

Test: chạy `python -m unittest discover -s tests -v` bằng Python của app. Tiến độ: [plan.md](plan.md). Chưa đối chiếu preprocessing DeepLab với notebook B1b hoặc đánh giá lại validation. Công cụ không dùng để chẩn đoán.

App Gradio chạy inference với U-Net EfficientNet-B3 của notebook ISIC 2018. Người dùng chọn CPU hoặc GPU bằng hai nút; mặc định CPU, GPU bị mờ khi PyTorch chưa nhận CUDA hoặc cấu hình model chỉ hỗ trợ CPU. Thanh ngưỡng 0–1 lấy mặc định từ config của model và có thể chỉnh trước khi chạy. Bấm chạy khi chưa tải ảnh không phát thông báo lỗi. Giao diện cho tải ảnh, kéo so sánh ảnh gốc với ảnh phủ mask và tải mask nhị phân PNG đúng kích thước ảnh gốc. Thời gian hiển thị đo riêng forward trên thiết bị đang dùng, có đồng bộ CUDA để tính cả thời gian GPU thực thi. Dung lượng hiển thị là kích thước file trên đĩa.

## Chạy trên Windows PowerShell

Máy hiện tại đã cài môi trường CUDA: **nhấp đúp `run.bat` trong Explorer** để mở app. Giữ cửa sổ lệnh mở và truy cập URL local được in trong cửa sổ. File `.ps1` dành cho chạy từ PowerShell, không nhấp đúp trong Explorer.

Mở PowerShell tại thư mục project. Dùng Python 3.12. Với máy NVIDIA, cài PyTorch CUDA theo [hướng dẫn chính thức của PyTorch](https://pytorch.org/get-started/previous-versions/). Cấu hình dưới dùng Torch 2.11.0 + torchvision 0.26.0, CUDA 12.8. Môi trường được đặt trên ổ C (ổ F hiện ít dung lượng), tách khỏi Python global:

```powershell
py -3.12 -m venv --system-site-packages "$env:LOCALAPPDATA\ISIC_Deploy\.venv"
& "$env:LOCALAPPDATA\ISIC_Deploy\.venv\Scripts\python.exe" -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
& "$env:LOCALAPPDATA\ISIC_Deploy\.venv\Scripts\python.exe" -m pip install -r requirements.txt
& "$env:LOCALAPPDATA\ISIC_Deploy\.venv\Scripts\python.exe" -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
.\run.bat
```

Môi trường local hiện dùng lại các dependency có sẵn qua `--system-site-packages`, với Torch/torchvision CUDA cài riêng trong venv. Mở [http://127.0.0.1:7860](http://127.0.0.1:7860). Những lần sau nhấp đúp `run.bat` hoặc gõ `.\run.bat` trong PowerShell. Chạy `python app.py` bằng Python global cũ vẫn dùng bản Torch CPU và GPU bị mờ. Máy chỉ dùng CPU có thể thay index `cu128` bằng `cpu`. Trên Linux, dùng `python3 -m venv .venv`, cài bằng `.venv/bin/python` rồi chạy `.venv/bin/python app.py`.

## Thêm model

```text
model/
  UNet_EfficientNetB3/
    inference.ts
    config.json
    result.json
  origin/
    UNet_EfficientNetB3.pt
  optimize/
    UNet_EfficientNetB3.pt
```

App quét file `.pt`, `.pth`, `.ts`, `.torchscript` trong `model/` và các thư mục con. Model hiện tại dùng `model/UNet_EfficientNetB3/inference.ts`, nạp trực tiếp bằng TorchScript. `config.json` cạnh file chứa ngưỡng đã tune `0.4199999272823334`, lấy từ `result.json` (thanh ngưỡng hiển thị khoảng `0,42`). Chọn model khác sẽ đặt lại thanh ngưỡng theo config của model đó. CUDA giữ FP16 của artifact; CPU chuyển trọng số FP16 sang FP32 trong RAM để tăng tốc. File model trên đĩa không đổi. Đổi precision hoặc thiết bị có thể làm mask khác nhẹ ở vùng sát ngưỡng, chưa đánh giá lại Dice/IoU trên tập validation.

Mặc định dùng đầu vào 256×256, adaptive preprocessing + ImageNet normalization và output logits (áp dụng sigmoid). `result.json` hiện tại không khai báo image_size/preprocess; chưa xác nhận các giá trị mặc định này khớp pipeline lúc đánh giá. Nếu đang mở app, khởi động lại sau khi cập nhật code; bấm **Quét lại** sau khi thêm file. Chỉ chép file model do mày hoặc người làm cùng tạo. TorchScript là artifact có mã thực thi khi được nạp.

| File | Cách dùng |
|---|---|
| `UNet_EfficientNetB3.pt` từ notebook gốc | Bỏ vào `origin/`. App đọc trọng số từ trường `model`, dựng lại U-Net EfficientNet-B3 và dùng adaptive preprocessing + ImageNet normalization như notebook gốc. Mặc định đầu vào 256×256, sigmoid và ngưỡng 0,5. |
| `UNet_EfficientNetB3.pt` cùng kiến trúc gốc | Bỏ vào `optimize/`. Hỗ trợ checkpoint PyTorch có `model`, `state_dict`, `model_state_dict` hoặc state_dict trực tiếp. |
| `student.pt` từ bộ thí nghiệm nén | Bỏ vào `optimize/`. App dựng lại kiến trúc nếu checkpoint có `arch` và `recipe` theo bộ thí nghiệm. |
| `inference.ts` | Bỏ vào `model/UNet_EfficientNetB3/` hoặc thư mục con khác trong `model/`. Chép kèm `config.json` có trường `threshold`; nếu thiếu config thì app đọc `result.json`, cuối cùng mặc định là 0,5. |
| Model dùng kiến trúc khác | Export TorchScript từ notebook tạo model, với input tensor `[1,3,H,W]` và output một kênh `[1,1,H,W]`. Đặt thông tin tiền xử lý cạnh file nếu khác mặc định. |

Thứ tự ưu tiên metadata: JSON trùng tên model (ví dụ `inference.json`) → `config.json` cùng thư mục → `result.json` (cho `inference.ts`) → mặc định. Mỗi model trong một thư mục riêng có thể dùng `config.json` riêng. Ví dụ với model nhận ảnh resize + ImageNet normalization, bỏ adaptive preprocessing:

```json
{
  "image_size": 256,
  "preprocess": "imagenet",
  "output": "logits",
  "threshold": 0.5
}
```

Dùng `"output": "probabilities"` nếu model đã có sigmoid. Nếu file `.pt` là state_dict của B0 theo cùng bộ source, có thể thêm `"arch": "b0"`. Model có mean/std khác ImageNet hoặc pipeline tùy chỉnh cần sửa `prepare_image()` trong `src/inference.py` theo notebook train. Đuôi `.pt` tự nó không cho biết kiến trúc hoặc yêu cầu tiền xử lý.

## Thời gian inference

Khi chọn GPU lần đầu, app chuẩn bị model và warm-up 3 lượt; nút có thể cần vài giây trước khi chuyển sang trạng thái được chọn. Những lần phân đoạn tiếp theo dùng cùng worker GPU và model đã chuẩn bị. Khởi động lại app hoặc nạp model khác có thể cần chuẩn bị lại.

Latency `20,54 ms` trong `result.json` được đo với FP16 trên GPU Tesla T4, batch 1, warm-up 20 lượt và đo 60 lượt. App đo riêng forward trên thiết bị đang dùng; thời gian chờ trên giao diện còn gồm nạp/JIT và khởi tạo CUDA ở lượt đầu, tiền xử lý, hậu xử lý, mã hóa ảnh, hàng đợi và truyền dữ liệu. Không so trực tiếp latency GPU đã warm-up với thời gian từ lúc bấm nút đến lúc hiện kết quả. Xem kiểm tra local tại [INFERENCE_CHECKS.md](INFERENCE_CHECKS.md).

## Hugging Face Spaces

Tạo Space dùng Gradio SDK rồi đưa source và file model được phép công bố lên Space. README đã khai báo `app.py` và phiên bản Gradio. Bộ source được kiểm tra local, chưa được triển khai lên một Space. Dùng ảnh minh họa được phép chia sẻ cho demo nghiên cứu.

## DeepLabV3+ ResNet50 (B1b) — additional model

The existing EfficientNet U-Net interface remains unchanged. A new dropdown choice
**DepLabV3+** is now available when the model checkpoint is present.

- Weights: [Google Drive checkpoint](https://drive.google.com/file/d/1wFlgQmS8qwqlPXopZRvxHiSiMeSGj17r/view) (`model.pth`; about 107 MB).
- At startup the app attempts to download missing B1b weights with `gdown`, verifies the SHA256 hash, and places them in `model/DeepLabV3Plus_ResNet50/`. If Google Drive permissions block download, the app still launches with the existing models.
- To install the model manually: download that exact `.pth` file into `model/DeepLabV3Plus_ResNet50/`, keep its `config.json` next to it, restart the app (or click **Quét lại**). Set `DEEPLAB_AUTO_DOWNLOAD=0` if automatic download is unwanted.
- This checkpoint contains `model_state_dict`, `epoch=24` and `val_dsc=0.9073448389665474`. It is loaded using `segmentation-models-pytorch==0.5.0` with `strict=True`. No pretrained weights are downloaded separately.
- The checkpoint does **not** store training preprocessing, output stride, atrous rates, or calibrated threshold. The sidecar assumes `256x256`, ImageNet normalization without adaptive cleaning, output logits, output stride 16, atrous rates (12,24,36) and threshold 0.5. These must be confirmed against the original **B1b training notebook** to claim identical inference results. Wrong atrous rates can change predictions even if `strict=True` succeeds.
- The 107 MB checkpoint is intentionally not committed to GitHub (the normal GitHub file limit is 100 MB). The SHA256 check prevents loading unexpected Drive content.

After starting the app, choose **DepLabV3+** or **UNet**. The original CPU/GPU controls, overlay, binary mask and download functions work the same way.
