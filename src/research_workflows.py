"""Batch, benchmark, analysis and local experiment history."""
from pathlib import Path
from time import perf_counter
import json
import tempfile
import platform

import gradio as gr
import numpy as np
import torch
from PIL import Image

from .inference import discover, read_metadata, GPU_WORKER, load_model, prepare_image
from .evaluation import evaluate
from .toolkit import (collect, image_id, load_image, binary_reference, infer,
                      new_run, save_report, digest, postprocess, boundary_metrics)


def batch(root, images, references, selected, device, split, progress=gr.Progress()):
    if not images or not selected:
        raise gr.Error('Chọn ảnh và ít nhất một model.')
    paths = discover(root)
    folder = new_run('dataset', {'models':selected,'device':device,'split':split})
    rows=[]
    with tempfile.TemporaryDirectory(prefix='isic-input-') as temporary:
        inputs=collect(images,Path(temporary)/'images')
        labels=collect(references,Path(temporary)/'labels')
        lookup={}
        for path in labels:
            lookup.setdefault(image_id(path),[]).append(path)
        counts={}
        for path in inputs:
            counts[image_id(path)]=counts.get(image_id(path),0)+1
        total=len(inputs)*len(selected)
        for i,path in enumerate(inputs):
            identifier=image_id(path)
            for j,key in enumerate(selected):
                progress((i*len(selected)+j,total),desc=f'{identifier} · {key}')
                row={'id':identifier,'input_name':path.name,'model':key,'device':device,'split':split,'error':None}
                try:
                    if counts[identifier]>1:
                        raise ValueError('ID ảnh trùng; cần sửa dữ liệu trước khi đánh giá.')
                    if len(lookup.get(identifier,[]))>1:
                        raise ValueError('ID ground truth trùng.')
                    model_path=paths[key]
                    threshold=read_metadata(model_path).get('threshold',.5)
                    model,result,wall=infer(load_image(path),model_path,device,threshold)
                    _,overlay,mask,elapsed,_=result
                    row.update(threshold=threshold,precision=str(model.dtype),checkpoint_sha256=digest(model_path),forward_ms=elapsed,end_to_end_ms=wall,
                               area_pixels=int((np.asarray(mask)>0).sum()),area_fraction=float((np.asarray(mask)>0).mean()))
                    row['model_config']=json.dumps(read_metadata(model_path),sort_keys=True)
                    output=folder/'images'/str(i)/str(j)
                    output.mkdir(parents=True)
                    mask.save(output/'mask.png');overlay.save(output/'overlay.png')
                    row['mask_path']=str((output/'mask.png').relative_to(folder))
                    if identifier in lookup:
                        reference=binary_reference(lookup[identifier][0])
                        metric,error=evaluate(mask,reference)
                        row.update(metric);row.update(boundary_metrics(mask,reference))
                        error.save(output/'error.png')
                    elif references:
                        row['error']='Thiếu ground truth; chỉ xuất dự đoán, không tính metric.'
                except Exception as exc:
                    row['error']=f'{type(exc).__name__}: {exc}'
                rows.append(row)
                yield rows,save_report(folder,rows),str(folder.name)
        unmatched=sorted(set(lookup)-set(counts))
        (folder/'unmatched_masks.json').write_text(json.dumps(unmatched),encoding='utf-8')
        yield rows,save_report(folder,rows),str(folder.name)


def benchmark(root,key,device,warmup,repeats):
    import psutil
    path=discover(root)[key]
    warmup,repeats=int(warmup),int(repeats)
    if not 0<=warmup<=100 or not 2<=repeats<=200:
        raise gr.Error('Warm-up 0–100, số lượt đo 2–200.')
    def run():
        model=load_model(path,'cuda' if device=='GPU' else 'cpu')
        x=torch.zeros(1,3,model.image_size,model.image_size,device=model.device,dtype=model.dtype)
        def sync():
            if model.device.type=='cuda':torch.cuda.synchronize(model.device)
        times=[]
        with torch.inference_mode():
            for _ in range(warmup):model.network(x)
            sync()
            if model.device.type=='cuda':torch.cuda.reset_peak_memory_stats(model.device)
            for _ in range(repeats):
                sync();start=perf_counter();model.network(x);sync();times.append((perf_counter()-start)*1000)
        peak=torch.cuda.max_memory_allocated(model.device) if model.device.type=='cuda' else None
        flops=None
        try:
            with torch.inference_mode(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as profile:
                model.network(x);sync()
            measured=sum(event.flops for event in profile.key_averages())
            flops=measured or None
        except RuntimeError:
            pass
        return model,times,peak,flops
    model,times,peak,flops=GPU_WORKER.submit(run).result() if device=='GPU' else run()
    image=Image.new('RGB',(model.image_size,model.image_size))
    _,_,wall=infer(image,path,device,model.threshold)
    row={'model':key,'device':device,'precision':str(model.dtype),'batch_size':1,'warmup':warmup,'iterations':repeats,
         'mean_ms':float(np.mean(times)),'median_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95)),
         'throughput_fps':1000/float(np.mean(times)),'segment_wall_ms':wall,'rss_bytes':psutil.Process().memory_info().rss,
         'peak_allocated_vram_bytes':peak,'parameters':sum(p.numel() for p in model.network.parameters()),
         'file_bytes':path.stat().st_size,'checkpoint_sha256':digest(path),'macs_approx':flops/2 if flops else None,'flops_supported_ops':flops,
         'counting_note':'torch.profiler with_flops: chỉ các toán tử được hỗ trợ (conv/matmul), không phải FLOPs đầy đủ; MACs xấp xỉ FLOPs/2. Null nếu không đo được. RSS snapshot, không phải peak.'}
    folder=new_run('benchmark',{'model':key,'device':device,'platform':platform.platform(),'image_size':model.image_size})
    files=save_report(folder,[row])
    return row,files


def analysis(root,image,reference,key,device,split,preprocess,lcc,holes,minimum):
    if image is None or reference is None:
        raise gr.Error('Cần ảnh và ground truth để phân tích.')
    if split!='Validation':
        raise gr.Error('Threshold sweep chỉ cho validation; không tune trên test.')
    path=discover(root)[key]
    model,result,_=infer(image,path,device,read_metadata(path).get('threshold',.5),preprocess)
    _,overlay,raw,_,probability=result
    evaluate(raw,reference)
    sweep=[]
    # Sweep at native network grid, then resize the binary mask as in normal inference.
    import cv2
    native=probability
    for threshold in np.linspace(0,1,51):
        mask=Image.fromarray(cv2.resize((native>=threshold).astype(np.uint8)*255,raw.size,interpolation=cv2.INTER_NEAREST))
        metric,_=evaluate(mask,reference)
        sweep.append({'threshold':float(threshold),**metric})
    processed=postprocess(raw,lcc,holes,int(minimum))
    alternate='adaptive' if preprocess=='imagenet' else 'imagenet'
    _,alternate_result,_=infer(image,path,device,model.threshold,alternate)
    alternate_metric,_=evaluate(alternate_result[2],reference)
    before,_=evaluate(raw,reference);after,error=evaluate(processed,reference)
    before.update(boundary_metrics(raw,reference));after.update(boundary_metrics(processed,reference))
    best=max(sweep,key=lambda row:row['dice'])
    folder=new_run('analysis',{'model':key,'device':device,'split':split,'preprocess':preprocess,'lcc':lcc,'holes':holes,'minimum':minimum,'best_threshold':best['threshold'],'checkpoint_sha256':digest(path)})
    from matplotlib.figure import Figure
    figure=Figure(figsize=(8,4));axis=figure.subplots()
    for name in ['dice','iou','precision','recall']:
        axis.plot([r['threshold'] for r in sweep],[r[name] if r[name] is not None else np.nan for r in sweep],label=name)
    axis.set(xlabel='Threshold (validation only)',ylabel='Metric',ylim=(0,1));axis.legend();figure.tight_layout()
    figure.savefig(folder/'threshold-sweep.png')
    raw.save(folder/'raw.png');processed.save(folder/'processed.png');error.save(folder/'error.png')
    files=save_report(folder,sweep)
    return [(raw,'Raw · '+preprocess),(alternate_result[2],'Raw · '+alternate),(processed,'Post-processed'),(error,'Error map')],{'raw':before,'alternate_preprocessing':alternate_metric,'postprocessed':after,'selected_threshold':best['threshold']},sweep,files,figure



def mount_workflows(root,choices):
    keys=[key for _,key in choices]
    with gr.Tab('Batch & Dataset'):
        images=gr.File(file_count='multiple',label='Ảnh hoặc ZIP')
        refs=gr.File(file_count='multiple',label='Ground truth hoặc ZIP (tùy chọn)')
        models=gr.CheckboxGroup(choices=choices,value=keys,label='Models')
        device=gr.Radio(['CPU','GPU'],value='CPU',label='Thiết bị')
        split=gr.Radio(['Validation','Test'],value='Validation',label='Split')
        run=gr.Button('Chạy batch');cancel=gr.Button('Hủy batch')
        table=gr.JSON(label='Kết quả từng ảnh, giữ cả lỗi');files=gr.File(file_count='multiple',label='CSV / JSON / ZIP');runid=gr.Textbox(label='Run ID')
        def run_batch(images, refs, models, device, split, progress=gr.Progress()):
            yield from batch(root,images,refs,models,device,split,progress)
        event=run.click(run_batch,[images,refs,models,device,split],[table,files,runid],concurrency_limit=1)
        cancel.click(fn=None,cancels=[event])
        gr.Markdown('Tối đa 500 ảnh / 500 MB. Khi hủy, giữ báo cáo đã xuất đến ảnh hoàn tất gần nhất. Run được lưu local trong ~/.isic2018ui/runs.')
    with gr.Tab('Benchmark'):
        model=gr.Dropdown(choices=choices,value=keys[0] if keys else None,label='Model')
        device=gr.Radio(['CPU','GPU'],value='CPU',label='Thiết bị')
        warmup=gr.Number(value=20,precision=0,label='Warm-up');repeats=gr.Number(value=60,precision=0,label='Lượt đo')
        run=gr.Button('Đo benchmark');result=gr.JSON();files=gr.File(file_count='multiple')
        run.click(lambda *args:benchmark(root,*args),[model,device,warmup,repeats],[result,files],concurrency_limit=1)
    with gr.Tab('Phân tích model'):
        image=gr.Image(type='pil',label='Ảnh validation');reference=gr.Image(type='pil',image_mode=None,label='Ground truth')
        model=gr.Dropdown(choices=choices,value=keys[0] if keys else None,label='Model');device=gr.Radio(['CPU','GPU'],value='CPU',label='Thiết bị')
        split=gr.Radio(['Validation','Test'],value='Validation',label='Split');preprocess=gr.Radio(['adaptive','imagenet'],value='imagenet',label='Preprocessing thử nghiệm')
        lcc=gr.Checkbox(label='Largest component');holes=gr.Checkbox(label='Fill holes');minimum=gr.Number(value=0,precision=0,label='Loại vùng nhỏ hơn (pixel)')
        run=gr.Button('Phân tích validation');gallery=gr.Gallery(columns=3);metrics=gr.JSON();sweep=gr.JSON(label='Threshold sweep');files=gr.File(file_count='multiple');plot=gr.Plot(label='Validation threshold sweep')
        run.click(lambda *args:analysis(root,*args),[image,reference,model,device,split,preprocess,lcc,holes,minimum],[gallery,metrics,sweep,files,plot],concurrency_limit=1)
