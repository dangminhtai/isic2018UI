"""Binary segmentation evaluation; never resize reference labels implicitly."""
import numpy as np
from PIL import Image


def evaluate(mask, reference):
    prediction = np.asarray(mask) > 0
    values = np.asarray(reference)
    if values.ndim != 2:
        raise ValueError('Ground truth phải là ảnh một kênh.')
    if prediction.shape != values.shape:
        raise ValueError('Ground truth phải cùng kích thước với ảnh dự đoán.')
    if not set(np.unique(values)).issubset({0, 1, 255}):
        raise ValueError('Ground truth chỉ chấp nhận nhãn 0/1 hoặc 0/255.')
    if 1 in values and 255 in values:
        raise ValueError('Ground truth trộn nhãn 1 và 255; chọn một quy ước nhị phân.')
    truth = values > 0
    tp = int((prediction & truth).sum())
    fp = int((prediction & ~truth).sum())
    fn = int((~prediction & truth).sum())
    tn = int((~prediction & ~truth).sum())
    def ratio(a, b):
        return a / b if b else None
    metrics = dict(
        dice=ratio(2*tp, 2*tp+fp+fn) if (tp+fp+fn) else 1.0,
        iou=ratio(tp, tp+fp+fn) if (tp+fp+fn) else 1.0,
        precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
        specificity=ratio(tn, tn+fp), tp=tp, fp=fp, fn=fn, tn=tn,
        area_pixels=int(prediction.sum()), area_fraction=float(prediction.mean()),
    )
    colors = np.zeros((*prediction.shape, 3), dtype=np.uint8)
    colors[:] = [35, 48, 60]
    colors[prediction & truth] = [15, 166, 143]
    colors[prediction & ~truth] = [204, 75, 124]
    colors[~prediction & truth] = [231, 163, 58]
    return metrics, Image.fromarray(colors)
