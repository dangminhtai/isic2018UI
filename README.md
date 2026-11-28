---
title: Phân đoạn tổn thương da
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
---

# Demo phân đoạn tổn thương da

App Gradio chạy inference CPU với U-Net EfficientNet-B3 của notebook ISIC 2018. Giao diện cho tải ảnh, chọn model, kéo so sánh ảnh gốc với ảnh phủ mask và tải mask nhị phân PNG đúng kích thước ảnh gốc. Thời gian hiển thị đo riêng lần chạy forward trên CPU. Dung lượng hiển thị là kích thước file trên đĩa, nên checkpoint có optimizer có thể lớn hơn artifact inference.

## Chạy trên Windows PowerShell

Mở PowerShell tại thư mục đã giải nén. Dùng Python 3.11 hoặc 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python app.py
```

Mở [http://127.0.0.1:7860](http://127.0.0.1:7860). Trên Linux, dùng `python3 -m venv .venv` và thay đường dẫn lệnh Python bằng `.venv/bin/python`.

## Thêm model

```text
model/
  origin/
    best.pt
  optimize/
    best.pt
```

Giữ cả hai tên `best.pt` hoặc dùng tên `UNet_EfficientNetB3.pt`. App tự phân biệt theo thư mục. Nếu đang mở app, bấm **Quét lại** sau khi copy xong. Chỉ chép file model do mày hoặc người làm cùng tạo. TorchScript là artifact có mã thực thi khi được nạp.

| File | Cách dùng |
|---|---|
| `best.pt` từ notebook gốc | Bỏ vào `origin/`. App đọc trọng số từ trường `model`, dựng lại U-Net EfficientNet-B3 và dùng adaptive preprocessing + ImageNet normalization như notebook gốc. Mặc định đầu vào 256×256, sigmoid và ngưỡng 0,5. |
| `best.pt` cùng kiến trúc gốc | Bỏ vào `optimize/`. Hỗ trợ checkpoint PyTorch có `model`, `state_dict`, `model_state_dict` hoặc state_dict trực tiếp. |
| `student.pt` từ bộ thí nghiệm nén | Bỏ vào `optimize/`. App dựng lại kiến trúc nếu checkpoint có `arch` và `recipe` theo bộ thí nghiệm. |
| `inference.ts` do E9 xuất | Bỏ vào `optimize/`, chép thêm `result.json` từ cùng thư mục export để app dùng threshold và backend của variant. |
| Model dùng kiến trúc khác | Export TorchScript từ notebook tạo model, với input tensor `[1,3,H,W]` và output một kênh `[1,1,H,W]`. Đặt thông tin tiền xử lý cạnh file nếu khác mặc định. |

Tên file JSON phải trùng tên model, chẳng hạn `model/optimize/best.json` cho `model/optimize/best.pt`. Trường hợp `inference.ts` cũng tự đọc `result.json` nếu không có `inference.json`. Ví dụ với model nhận ảnh resize + ImageNet normalization, bỏ adaptive preprocessing:

```json
{
  "image_size": 256,
  "preprocess": "imagenet",
  "output": "logits",
  "threshold": 0.5
}
```

Dùng `"output": "probabilities"` nếu model đã có sigmoid. Nếu `best.pt` là state_dict của B0 theo cùng bộ source, có thể thêm `"arch": "b0"`. Model có mean/std khác ImageNet hoặc pipeline tùy chỉnh cần sửa `prepare_image()` trong `src/inference.py` theo notebook train. Đuôi `.pt` tự nó không cho biết kiến trúc hoặc yêu cầu tiền xử lý.

## Hugging Face Spaces

Tạo Space dùng Gradio SDK rồi đưa source và file model được phép công bố lên Space. README đã khai báo `app.py` và phiên bản Gradio. Bộ source được kiểm tra local, chưa được triển khai lên một Space. Dùng ảnh minh họa được phép chia sẻ cho demo nghiên cứu.
