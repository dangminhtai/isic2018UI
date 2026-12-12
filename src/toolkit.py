"""Local research runs and bounded input handling."""
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
from time import perf_counter
from functools import lru_cache
import csv
import hashlib
import json
import os
import re
import tempfile
import uuid
import zipfile

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from .evaluation import evaluate
from .inference import GPU_WORKER, load_model, segment, read_metadata

RUN_ROOT = Path(os.environ.get('ISIC_RUN_DIR', Path.home()/'.isic2018ui'/'runs'))
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}


def digest(path):
    path=Path(path)
    stat=path.stat()
    return _digest(path.resolve(),stat.st_size,stat.st_mtime_ns)


@lru_cache(maxsize=16)
def _digest(path, size, modified):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def infer(image, path, device, threshold, preprocess=None):
    from dataclasses import replace
    def run():
        model = load_model(path, 'cuda' if device == 'GPU' else 'cpu')
        if preprocess:
            model = replace(model, preprocess=preprocess)
        start = perf_counter()
        result = segment(image, model, threshold, return_probability=True)
        return model, result, (perf_counter()-start)*1000
    if image.width*image.height>20_000_000:
        raise ValueError('Ảnh vượt 20 megapixel.')
    try:
        return GPU_WORKER.submit(run).result() if device == 'GPU' else run()
    except torch.cuda.OutOfMemoryError as exc:
        raise ValueError('GPU hết bộ nhớ. Đóng tác vụ GPU khác hoặc chọn CPU.') from exc


def load_image(path):
    with Image.open(path) as image:
        if image.width*image.height > 20_000_000:
            raise ValueError('Ảnh vượt 20 megapixel.')
        return ImageOps.exif_transpose(image).convert('RGB')


def binary_reference(path):
    with Image.open(path) as image:
        if image.width*image.height>20_000_000:
            raise ValueError('Ground truth vượt 20 megapixel.')
        image.load()
        return image.copy()


def image_id(path):
    stem = Path(path).stem
    match = re.search(r'ISIC_\d+', stem, flags=re.I)
    return match.group(0).upper() if match else re.sub(r'_segmentation$', '', stem, flags=re.I)


def collect(files, destination):
    """Copy archive members without trusting their paths; cap expanded size/count."""
    result = []
    total = 0
    for filename in files or []:
        path = Path(filename)
        if path.suffix.lower() != '.zip':
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError('Chỉ nhận ảnh hoặc ZIP.')
            total += path.stat().st_size
            result.append(path)
        else:
            with zipfile.ZipFile(path) as archive:
                for member in archive.infolist():
                    name = PurePosixPath(member.filename.replace('\\', '/'))
                    if name.is_absolute() or '..' in name.parts or ':' in member.filename:
                        raise ValueError('ZIP chứa đường dẫn không an toàn.')
                    if member.is_dir():
                        continue
                    total += member.file_size
                    if total > 500_000_000 or len(result) >= 500:
                        raise ValueError('Tối đa 500 ảnh / 500 MB sau giải nén.')
                    if name.suffix.lower() not in IMAGE_EXTENSIONS:
                        raise ValueError('ZIP chỉ được chứa ảnh.')
                    target = Path(destination)/f'{len(result):04d}'/name.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as source, target.open('wb') as output:
                        import shutil
                        shutil.copyfileobj(source, output)
                    result.append(target)
        if total > 500_000_000 or len(result) > 500:
            raise ValueError('Tối đa 500 ảnh / 500 MB.')
    return result


def new_run(kind, config):
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    folder = RUN_ROOT/run_id
    folder.mkdir(parents=True)
    config = {**config, 'run_id': run_id, 'kind': kind, 'timestamp': datetime.now(timezone.utc).isoformat(),
              'torch': torch.__version__, 'cuda': torch.version.cuda, 'threads': torch.get_num_threads(),
              'hardware': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
              'seed': None, 'seed_note': 'Inference eval; no stochastic training seed applied.'}
    (folder/'config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding='utf-8')
    return folder


def save_report(folder, rows):
    (folder/'results.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (folder/'results.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key:("'"+value if isinstance(value,str) and value.startswith(('=','+','-','@','\t','\r')) else value) for key,value in row.items()})
    summary = {}
    for model in sorted({row.get('model','') for row in rows}):
        valid = [r for r in rows if r.get('model') == model and r.get('dice') is not None and not r.get('error')]
        values = np.array([r['dice'] for r in valid])
        summary[model] = {'n': len(valid)}
        if len(valid):
            tp,fp,fn = [sum(r.get(k,0) for r in valid) for k in ['tp','fp','fn']]
            summary[model].update(mean=float(values.mean()), median=float(np.median(values)), std=float(values.std()), p95=float(np.percentile(values,95)), micro_dice=2*tp/(2*tp+fp+fn) if tp+fp+fn else 1.)
    (folder/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    archive = folder/'artifacts.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as output:
        for path in folder.rglob('*'):
            if path.is_file() and path != archive:
                output.write(path,path.relative_to(folder))
    return [download_copy(path) for path in [folder/'results.csv', folder/'results.json', archive]]


def download_copy(path):
    import shutil
    target=Path(tempfile.gettempdir())/'isic-downloads'/Path(path).parent.name/Path(path).name
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(path,target)
    return str(target)


def export_pdf(run_id):
    """Generate a report only for a known local run, never arbitrary paths."""
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    folder = RUN_ROOT/run_id
    if folder.parent != RUN_ROOT or not re.fullmatch(r'[A-Za-z0-9-]+',run_id):
        raise ValueError('Run ID không hợp lệ.')
    config=json.loads((folder/'config.json').read_text(encoding='utf-8'))
    rows=json.loads((folder/'results.json').read_text(encoding='utf-8'))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    fig=Figure(figsize=(7,3));ax=fig.subplots()
    scores=[r['dice'] for r in rows if r.get('dice') is not None]
    if scores:ax.hist(scores,bins=10);ax.set_xlabel('Dice');ax.set_ylabel('Samples')
    else:ax.text(.5,.5,'No ground-truth metrics',ha='center')
    chart=folder/'distribution.png';fig.savefig(chart)
    output=folder/'report.pdf';pdf=canvas.Canvas(str(output))
    pdf.setTitle('ISIC Research Report '+run_id)
    y=800
    def line(text):
        nonlocal y
        if y<60:pdf.showPage();y=800
        pdf.setFont('Helvetica',9);pdf.drawString(35,y,str(text).encode('ascii','backslashreplace').decode()[:115]);y-=14
    line('ISIC Research Report - research only, not for diagnosis');line(run_id)
    for key,value in config.items():line(f'{key}: {value}')
    line('Results (full precision and complete rows: results.csv/results.json)')
    for row in rows:
        line(' | '.join(f'{key}={row.get(key)}' for key in ['id','model','threshold','dice','iou','forward_ms','error']))
    pdf.showPage();pdf.drawImage(str(chart),35,470,width=520,height=220,preserveAspectRatio=True)
    images=list(folder.glob('images/*/*/overlay.png'))[:2]+list(folder.glob('*/overlay.png'))[:2]
    for i,path in enumerate(images[:2]):pdf.drawImage(ImageReader(str(path)),35+i*265,180,width=250,height=240,preserveAspectRatio=True)
    pdf.save()
    return download_copy(output)


def postprocess(mask, lcc=False, holes=False, minimum=0):
    binary = (np.asarray(mask)>0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary,8)
    if lcc and count>1:
        binary = (labels == 1+np.argmax(stats[1:,cv2.CC_STAT_AREA])).astype(np.uint8)
    if minimum:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary,8)
        keep = [i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=minimum]
        binary = np.isin(labels,keep).astype(np.uint8)
    if holes:
        padded = np.pad(binary,1)
        flood = padded.copy()
        cv2.floodFill(flood,None,(0,0),1)
        binary = np.maximum(padded,1-flood)[1:-1,1:-1]
    return Image.fromarray(binary*255)


def boundary_metrics(mask, reference):
    from scipy.ndimage import binary_erosion, distance_transform_edt
    a,b = np.asarray(mask)>0,np.asarray(reference)>0
    if not a.any() and not b.any():
        return {'boundary_iou':1.,'hd95_px':0.}
    if not a.any() or not b.any():
        return {'boundary_iou':0.,'hd95_px':None}
    ea,eb = a & ~binary_erosion(a), b & ~binary_erosion(b)
    da,db = distance_transform_edt(~ea),distance_transform_edt(~eb)
    distances = np.concatenate([db[ea],da[eb]])
    ba,bb = a & (da<=2),b & (db<=2)
    return {'boundary_iou':float((ba&bb).sum()/(ba|bb).sum()), 'hd95_px':float(np.percentile(distances,95))}
