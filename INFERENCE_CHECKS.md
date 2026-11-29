# Kiểm tra inference — 2026-11-29

## Tối ưu warm-up GPU

- Đã thêm worker GPU duy nhất cho chuẩn bị model và inference để giữ cùng thread thực thi. Chọn GPU nạp model và chạy 3 forward warm-up với tensor 256×256 đúng dtype trong inference_mode; vẫn giữ tối ưu JIT.
- PASS: chuẩn bị lần đầu 4462 ms. Trên 3 ảnh mẫu mới, forward lần đầu/lặp tương ứng 7,89/7,81; 7,55/8,15; 9,55/8,66 ms. Mask lần đầu và lặp giống nhau tuyệt đối trên mỗi ảnh.
- PASS: callback GPU trả ảnh đúng kích thước, trạng thái GPU; CPU và bấm chạy khi chưa có ảnh vẫn hoạt động.
- Chi phí khởi động chuyển sang lúc chọn GPU; không biến mất. Đây là số đo local ngắn, không phải cam kết latency mọi máy. Chưa đo lại trình duyệt sau sửa.

## Tách nguyên nhân chậm GPU qua nút Chạy

Thử server Gradio thật, chọn GPU qua API của nút GPU rồi gọi `/predict` theo A/A/A/B/B/B/C/C/C. Ghi thread ID, object ID của model, cache miss và thời gian forward ngay trong callback.

- CONFIRMED: cả 9 request chạy cùng thread 8732 và cùng object model; đúng 1 cache miss ở lượt đầu. Cache model không bị mất khi đổi ảnh.
- Forward A: 8906,03 / 2551,16 / 34,74 ms. B mới: 34,54 / 34,19 / 70,64 ms. C mới: 34,52 / 34,86 / 34,71 ms.
- Thời gian callback sau khi nóng khoảng 129–327 ms. API client wall time khoảng 3,6–4,0 giây trong môi trường thử dù callback đã nhanh; chưa tách chi tiết upload, polling và tải file client. Không gán thời gian API client đó cho GPU.

Phép thử tách JIT trong một tiến trình khác, cùng một tensor ảnh FP16 CUDA 256×256; mỗi hàng nạp một TorchScript model mới. Chỉ đổi context `torch.jit.optimized_execution(True/False)`, không sửa file model hoặc source chạy app.

| Cấu hình | Năm forward liên tiếp (ms) |
|---|---|
| Mặc định, model mới 1 | 3159,07 / 964,87 / 7,61 / 7,55 / 7,35 |
| Tắt JIT optimization, model mới 1 | 41,50 / 12,01 / 8,26 / 8,18 / 7,80 |
| Mặc định, model mới 2 | 279,25 / 937,51 / 25,13 / 25,37 / 25,21 |
| Tắt JIT optimization, model mới 2 | 47,02 / 26,89 / 26,85 / 27,16 / 26,97 |

- CONFIRMED: bật tối ưu executor TorchScript tạo thêm độ trễ lớn ở hai forward đầu; context tắt tối ưu loại bỏ mức chậm đó trong thử nghiệm. Kết hợp CUDA/cuDNN khởi tạo lần đầu có thể làm lượt đầu cao hơn; chưa tách từng cơ chế nội bộ.
- Source hiện tại nạp model lười trong `predict()`, loader trả model ngay sau `.to(device)` và chưa warm-up trước khi người dùng chạy ảnh.
- Chưa đổi production sang tắt JIT: output xác suất khác tối đa 0,00360, mask ở threshold 0,42 khác 0,0763% pixel trên một ảnh mẫu. Không kết luận chất lượng tương đương trên validation.
- Hướng xử lý ưu tiên: chuẩn bị và warm-up model bằng cùng shape/dtype/device/inference mode trước lượt phân đoạn người dùng, giữ nguyên đường thực thi đã tối ưu. Cần đo và kiểm tra riêng nếu triển khai.
- Nguồn đối chiếu: https://github.com/pytorch/pytorch/blob/v2.11.0/torch/jit/_fuser.py (`optimized_execution`) và source cuDNN convolution cùng phiên bản (`Conv_v8.cpp`). Các số đo trên là thực nghiệm local.
- Log JSON: `%LOCALAPPDATA%\ISIC_Deploy\gradio-gpu-profile.json`, `%LOCALAPPDATA%\ISIC_Deploy\jit-ablation.json`.

## Chẩn đoán lần đầu của một ảnh

Đo trực tiếp callback thật trên RTX 3050 Ti, CUDA FP16, 2 CPU threads, threshold 0,42. Thứ tự ảnh A/A/A/B/B/A/C/C/B, model giữ nguyên. B và C là ảnh mới sau khi A đã chạy. Bọc timing các hàm bằng monkeypatch trong tiến trình thử, không sửa luồng xử lý production. Có đo thêm postprocess ImageSlider/Image của Gradio, cache ảnh nằm trong thư mục tạm riêng.

| Lượt | Nạp model (ms) | Tiền xử lý (ms) | Forward GPU (ms) | Callback tổng (ms) | Gradio xuất PNG (ms) |
|---|---:|---:|---:|---:|---:|
| A lần 1 | 633,21 | 141,45 | 3108,05 | 3930,88 | 106,71 |
| A lần 2 | 0,12 | 41,93 | 938,87 | 1005,16 | 117,36 |
| A lần 3 | 0,12 | 41,27 | 7,92 | 76,76 | 118,25 |
| B lần 1 | 0,11 | 39,26 | 8,77 | 68,49 | 44,65 |
| B lần 2 | 0,13 | 38,21 | 8,89 | 69,56 | 45,25 |
| C lần 1 | 0,12 | 40,65 | 7,95 | 114,97 | 299,66 |
| C lần 2 | 0,11 | 40,45 | 8,85 | 114,83 | 298,37 |

- CONFIRMED: độ trễ nhiều giây nằm chủ yếu trong `model.network(x)` ở các lượt đầu. Loader chỉ tạo model khi predict gọi lần đầu và chưa warm-up trước đó. Cache model có đúng 1 miss và 8 hit trong toàn bộ 9 lượt; đổi ảnh không nạp lại model.
- CONFIRMED: mọi ảnh vào model đều resize 256×256. B/C mới không tái hiện mức chậm nhiều giây. Không có cache phân đoạn theo nội dung ảnh trong source app.
- CONFIRMED từ source Gradio đang cài: `save_pil_to_cache()` mã hóa và ghi file mỗi lượt, không bỏ qua encode/write khi nội dung trùng. Phỏng đoán Gradio bỏ bước tạo PNG ở lần chạy lặp không phù hợp với source này.
- INFERENCE: nguyên nhân phía forward phù hợp chi phí khởi động CUDA/cuDNN/TorchScript và tối ưu các lượt đầu; chưa tách riêng thời gian từng cơ chế C++ nội bộ.
- UNVERIFIED: chưa tái hiện hiện tượng *mỗi ảnh mới* đều chậm nhiều giây, chưa đo browser cache/mạng/render trong phép thử này. Ảnh C 1504×1129 mất khoảng 299 ms để xuất 3 PNG cả lần đầu và lần lặp, khác với forward 8–9 ms.
- Số đo là một lượt chẩn đoán, không phải benchmark ổn định hay tốc độ cam kết; khác đợt đo 34–35 ms trước đó.
- Log JSON chi tiết: `%LOCALAPPDATA%\ISIC_Deploy\first-image-profile.json`.

## Launcher Windows

- Đã thêm `run.bat` để nhấp đúp từ Explorer, dùng đúng Python CUDA trong venv ở ổ C. `run.ps1` dành cho PowerShell.
- PASS: chạy chính `run.bat` bằng cmd từ một thư mục làm việc khác; app khởi động và trả config Gradio, nút GPU enabled, thanh ngưỡng 0–1 lấy mặc định khoảng 0,42.
- Đã dừng đúng cây tiến trình do phép thử tạo sau khi xác minh. Cửa sổ launcher giữ lỗi để đọc nếu app không khởi động được.

## Tiến độ hỗ trợ GPU

- Đã xác nhận: NVIDIA GeForce RTX 3050 Ti Laptop GPU, VRAM 4 GB, driver 610.47; tên đầy đủ lấy qua PyTorch CUDA.
- Nguyên nhân CPU trước đó: interpreter global cài `torch 2.11.0+cpu`, loader cố định CPU, tensor đầu vào cũng ở CPU.
- Đã sửa code: người dùng chọn CPU/GPU, giữ FP16 trên CUDA; model quantized chạy CPU; đồng bộ CUDA khi đo forward; copy output về CPU trước NumPy. Giao diện chỉ ghi CPU/GPU.
- PASS: tải xong wheel Torch 2,75 GB, SHA-256 khớp checksum chính thức; đã cài Torch 2.11.0+cu128 và torchvision 0.26.0+cu128 trong `%LOCALAPPDATA%\ISIC_Deploy\.venv` ở ổ C. `run.ps1` sử dụng interpreter này.
- PASS GPU thực tế: Torch nhận RTX 3050 Ti; model và tham số nằm trên CUDA, giữ FP16; cả 3 ảnh mẫu trả mask nhị phân đúng kích thước, link PNG và trạng thái GPU; nút GPU được bật. Chọn CPU lại nạp model CPU/FP32 thành công.
- Forward sau khi nóng: 34,17–34,90 ms trên 8 lượt đo; một lượt trước đó còn khởi động/JIT mất 2396,65 ms. Đây là kiểm tra ngắn, không phải benchmark 60 lượt. Chưa đo lại toàn bộ thời gian upload đến render trình duyệt.

## Kiểm tra điều khiển giao diện

- PASS (callback và Edge headless): có hai nút CPU/GPU, CPU chọn được; GPU thực sự disabled và mờ khi Torch CUDA chưa sẵn sàng.
- PASS: thanh ngưỡng có giới hạn 0–1, mặc định lấy từ `model/UNet_EfficientNetB3/config.json` (threshold đã tune, sao từ result.json).
- PASS (kiểm tra logic): thay model đặt lại ngưỡng từ metadata; chuyển CPU/GPU cập nhật lựa chọn; nhánh GPU được kiểm tra trạng thái bằng mock CUDA availability, chưa tính là chạy GPU thật.
- PASS: ngưỡng 0 và 1 hoạt động; fixture logits = 0 cho mask trắng với threshold 0,49 và mask đen với threshold 0,51; ảnh mẫu thực tế chạy được trên CPU với threshold tùy chọn 0,37, đúng kích thước, có link PNG, trạng thái không chứa CUDA/FP32.
- PASS (callback và trình duyệt): bấm Chạy khi chưa tải ảnh không ném lỗi, không xuất error toast, không đổi trạng thái/kết quả cũ.
- PASS: CPU fallback vẫn chạy được sau thay đổi loader. GPU chưa sẵn sàng bị chặn ở backend cả khi gọi trực tiếp.
- PASS: cài đặt và smoke test GPU thực tế đã hoàn tất. Tác vụ cài tự động trước đó dừng vì cú pháp Tee-Object ghi log, đã cài lại bằng wheel tải xong và kiểm tra thành công. Log kết quả UTF-8: `%LOCALAPPDATA%\ISIC_Deploy\cuda-setup.log`.

## Lịch sử kiểm tra CPU

Môi trường: Windows, Intel Core i5-12500H, PyTorch 2.11.0+cpu, 2 Torch threads; CUDA không khả dụng trong môi trường Python này.

- PASS: SHA-256 `inference.ts` trùng `deployment_sha256` trong `result.json`; file giữ nguyên sau khi nạp FP32.
- PASS: app lấy threshold `0.4199999272823334` từ `result.json`; ưu tiên `inference.json` nếu tồn tại.
- PASS: FP16 TorchScript được chuyển thành FP32 trong RAM trên CPU.
- PASS: cả 3 ảnh `.webp` trong `ImageTest` chạy được qua callback; mask nhị phân đúng kích thước ảnh gốc, đúng phép sigmoid + threshold + resize, có link PNG và hiển thị ngưỡng `0,42`.
- PASS: gọi `/predict` qua server Gradio local trả file mask, link tải PNG và ngưỡng `0,42`. Lượt client đầu tiên gồm upload và chờ kết quả mất 2644,03 ms; số này bao gồm chi phí ngoài forward.

## Phép đo thực tế

Một ảnh mẫu, cùng tensor đã tiền xử lý 256×256, batch 1, 4 forward liên tiếp; lượt đầu gồm chi phí khởi động TorchScript. Đây là kiểm tra chẩn đoán ngắn, không phải benchmark 60 lượt như export.

| Precision CPU | Lượt đầu (ms) | Ba lượt sau (ms) |
|---|---:|---|
| FP16 trước sửa | 3405,18 | 3104,41 / 3339,96 / 3127,84 |
| FP32 sau chuyển trong RAM | 396,26 | 202,28 / 45,20 / 49,21 |

Tiền xử lý riêng ảnh này: 149,26 ms. Nạp model: FP16 283,79 ms; FP32 gồm chuyển dtype 348,11 ms. Các số đo có thể thay đổi theo tải máy.

Sau sửa, callback `app.predict` trên 3 ảnh mẫu mất 281,11 / 109,89 / 83,60 ms. Callback gồm lấy model, segment và tạo link PNG; không tính upload, hàng đợi Gradio, serialize ảnh kết quả, mạng hay render trình duyệt. Model đã có trong cache của tiến trình; không đại diện cold start.

## Giới hạn

- `result.json` báo 20,5387 ms trên Tesla T4 / CUDA / FP16, warm-up 20, đo 60 lượt. Đây là dữ liệu export, chưa chạy lại GPU tại local.
- FP32 khác FP16 ở 0,0916% / 0,0122% / 0,0046% pixel mask trên lưới 256×256 của 3 ảnh mẫu, cùng ngưỡng tune. Sai lệch xác suất tuyệt đối lớn nhất lần lượt 0,00315 / 0,00350 / 0,00509.
- NOT TESTED: Dice/IoU trên tập validation sau chuyển FP32; 3 ảnh mẫu không có ground truth để kết luận chất lượng tương đương.
- UNVERIFIED: nguyên nhân cụ thể từng lần chờ 7 giây người dùng báo; chưa có trace của lượt đó. FP16 CPU đã tái hiện độ trễ trên 3 giây; nạp/JIT, xử lý ảnh, queue và truyền/render có thể tăng tổng thời gian.
- UNVERIFIED: `result.json` không ghi image_size/preprocess. App tiếp tục dùng mặc định 256×256 và adaptive + ImageNet normalization.
