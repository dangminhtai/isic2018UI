"""Research comparison controls, using the existing inference pipeline."""
import gradio as gr
import cv2
import numpy as np
from .toolkit import infer, new_run, save_report, digest
from .inference import discover, load_model, segment, segment_on_gpu, read_metadata
from .evaluation import evaluate


def mount(root, choices):
    from .research_workflows import mount_workflows
    def compare(image, reference, selected, device, first_threshold, second_threshold):
        if image is None or not selected:
            return [], [], [], [], [], []
        if image.width * image.height > 20_000_000:
            raise gr.Error('Ảnh vượt giới hạn 20 megapixel.')
        paths = discover(root)
        overlays, masks, errors, rows, probabilities, records = [], [], [], [], [], []
        folder = new_run('comparison', {'models':selected,'device':device,'thresholds':[first_threshold,second_threshold]})
        thresholds = [first_threshold, second_threshold]
        for index, key in enumerate(selected):
            path = paths.get(key)
            if path is None:
                raise gr.Error('Model không còn tồn tại; hãy khởi động lại ứng dụng.')
            threshold = thresholds[index] if index < 2 else read_metadata(path).get('threshold', .5)
            model, result, wall = infer(image,path,device,threshold)
            _, overlay, mask, elapsed, probability = result
            name = dict((value, label) for label, value in choices).get(key, key)
            overlays.append((overlay, name))
            masks.append((mask, name))
            probabilities.append((cv2.resize(probability,mask.size,interpolation=cv2.INTER_LINEAR),name+' · 0 noir → 1 blanc'))
            metric = {'area_pixels':int((np.asarray(mask)>0).sum()),'area_fraction':float((np.asarray(mask)>0).mean())}
            if reference is not None:
                try:
                    metric, error = evaluate(mask, reference)
                except ValueError as exc:
                    raise gr.Error(str(exc)) from exc
                errors.append((error, name))
            rows.append([name, threshold, round(elapsed, 2)] + [metric.get(k) for k in ['dice','iou','precision','recall','specificity','area_pixels','area_fraction']])
            output=folder/str(index);output.mkdir()
            mask.save(output/'mask.png');overlay.save(output/'overlay.png')
            records.append({'model':key,'threshold':threshold,'device':device,'precision':str(model.dtype),'forward_ms':elapsed,'end_to_end_ms':wall,'checkpoint_sha256':digest(path),**metric})
        return overlays, masks, errors, rows, probabilities, save_report(folder,records)

    with gr.Tab('So sánh & Ground truth'):
        gr.Markdown('## Đối chiếu mô hình\nMetrics chỉ xuất hiện khi có ground truth cùng kích thước, một kênh với nhãn 0/1 hoặc 0/255.')
        with gr.Row():
            image = gr.Image(type='pil', image_mode='RGB', label='Ảnh đầu vào')
            reference = gr.Image(type='pil', image_mode=None, label='Ground truth (tùy chọn)')
        selected = gr.CheckboxGroup(choices=choices, value=[key for _, key in choices], label='Mô hình')
        device = gr.Radio(['CPU', 'GPU'], value='CPU', label='Thiết bị')
        with gr.Row():
            a = gr.Slider(0, 1, value=read_metadata(discover(root)[choices[0][1]]).get('threshold', .5) if choices else .5, step=.01, label='Ngưỡng model thứ nhất được chọn')
            b = gr.Slider(0, 1, value=read_metadata(discover(root)[choices[1][1]]).get('threshold', .5) if len(choices)>1 else .5, step=.01, label='Ngưỡng model thứ hai được chọn')
        run = gr.Button('Chạy so sánh', variant='primary')
        overlays = gr.Gallery(label='Ảnh phủ mask', columns=2)
        masks = gr.Gallery(label='Mask nhị phân', columns=2)
        errors = gr.Gallery(label='Error map: TP xanh · FP hồng · FN vàng · TN tối', columns=2)
        probabilities = gr.Gallery(label='Probability map · đen = 0, trắng = 1 (nội suy để xem)', columns=2)
        files = gr.File(file_count='multiple',label='Xuất mask, overlay, cấu hình và báo cáo')
        metrics = gr.Dataframe(headers=['Model','Threshold','Forward ms','Dice','IoU','Precision','Recall','Specificity','Diện tích pixel','Tỷ lệ'], interactive=False)
        gr.Markdown('Hai mask rỗng: Dice/IoU = 1. Các tỷ số không có mẫu số hiển thị trống. Chưa đối chiếu preprocessing DeepLab với notebook gốc.')
        run.click(compare, [image, reference, selected, device, a, b], [overlays, masks, errors, metrics, probabilities, files], concurrency_limit=1)
    mount_workflows(root, choices)
