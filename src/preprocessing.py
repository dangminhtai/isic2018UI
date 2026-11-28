import math
from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np

PIPELINE_VERSION = "FINAL_ADAPTIVE_DATA_R2_2026-10-01"

@dataclass
class PreprocessConfig:
    # Hair: conservative multi-orientation detector.
    hair_abs_threshold: int = 16
    hair_percentile: float = 98.7
    hair_min_area: int = 4
    hair_max_area: int = 1000
    hair_min_span: float = 10.0
    hair_min_elongation: float = 3.5
    hair_max_thickness: float = 6.0
    hair_max_fraction: float = 0.10

    # Ruler / dark straight marks.
    ruler_min_span: float = 28.0
    ruler_min_elongation: float = 7.0
    ruler_max_thickness: float = 8.0
    ruler_max_fraction: float = 0.05

    # Colored ink / color-chart-like unnatural marks.
    ink_max_fraction: float = 0.08
    ink_min_saturation: int = 85

    # Specular highlight.
    specular_value_min: int = 238
    specular_sat_max: int = 80
    specular_tophat_min: int = 8
    specular_max_fraction: float = 0.025

    # Bubble / gel high-confidence rings only.
    bubble_hough_param2: float = 18.0
    bubble_min_radius: int = 3
    bubble_max_radius: int = 16
    bubble_max_fraction: float = 0.035

    # Vignette / black corners.
    vignette_gray_max: int = 26
    vignette_max_fraction: float = 0.08

    # Repair safety.
    inpaint_radius: int = 3
    total_inpaint_max_fraction: float = 0.12

    # Color constancy.
    color_cast_trigger: float = 0.30
    sog_p: float = 6.0
    color_gain_min: float = 0.92
    color_gain_max: float = 1.08
    color_constancy_blend: float = 0.40

    # Uneven illumination / shading.
    lowfreq_sigma: float = 32.0
    lowfreq_cv_trigger: float = 0.10
    illumination_strength: float = 0.45
    illumination_gain_min: float = 0.85
    illumination_gain_max: float = 1.18

    # Global brightness.
    dark_median_trigger: float = 88.0
    bright_median_trigger: float = 202.0
    gamma_target: float = 0.52
    gamma_min: float = 0.80
    gamma_max: float = 1.22

    # Low contrast. CLAHE is gated because unconditional enhancement can hurt.
    low_contrast_trigger: float = 0.24
    clahe_clip: float = 1.4
    clahe_grid: Tuple[int,int] = (8,8)
    clahe_blend: float = 0.22

    # Impulse-like noise: very conservative.
    noise_sigma_trigger: float = 13.0
    denoise_blend: float = 0.15

CFG = PreprocessConfig()


def ensure_rgb_u8(img: np.ndarray) -> np.ndarray:
    x = np.asarray(img)
    if x.ndim != 3 or x.shape[2] != 3 or x.dtype != np.uint8:
        raise ValueError(f"Expected HxWx3 RGB uint8, got shape={x.shape}, dtype={x.dtype}")
    return x


def mask_fraction(mask: np.ndarray) -> float:
    return float(np.count_nonzero(mask)) / float(mask.size)


def robust_spread(channel: np.ndarray) -> float:
    p5, p95 = np.percentile(channel.astype(np.float32), [5,95])
    return float((p95-p5)/255.0)


def color_cast_score(img_rgb: np.ndarray, eps: float = 1e-6) -> float:
    m = ensure_rgb_u8(img_rgb).astype(np.float32).reshape(-1,3).mean(0)
    return float((m.max()-m.min())/(m.mean()+eps))


def low_frequency_cv(img_rgb: np.ndarray, sigma: float = 32.0, eps: float = 1e-6) -> float:
    lab = cv2.cvtColor(ensure_rgb_u8(img_rgb), cv2.COLOR_RGB2LAB)
    L = lab[...,0].astype(np.float32)
    field = cv2.GaussianBlur(L,(0,0),sigmaX=float(sigma),sigmaY=float(sigma))
    return float(field.std()/(field.mean()+eps))


def estimate_noise_sigma(img_rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(ensure_rgb_u8(img_rgb),cv2.COLOR_RGB2GRAY).astype(np.float32)
    med = cv2.medianBlur(gray.astype(np.uint8),3).astype(np.float32)
    residual = gray-med
    mad = np.median(np.abs(residual-np.median(residual)))
    return float(1.4826*mad)


def make_line_kernel(length: int, angle_deg: float) -> np.ndarray:
    length = int(length)
    if length % 2 == 0:
        length += 1
    k = np.zeros((length,length),np.uint8)
    c=length//2
    a=math.radians(float(angle_deg))
    dx=int(round(c*math.cos(a))); dy=int(round(c*math.sin(a)))
    cv2.line(k,(c-dx,c-dy),(c+dx,c+dy),1,1)
    return k


def component_geometry(coords_yx: np.ndarray) -> tuple[float,float,float,float]:
    """elongation, span, mean-thickness proxy, eccentricity."""
    if len(coords_yx) < 3:
        return 0.0,0.0,999.0,0.0
    xy=coords_yx[:,::-1].astype(np.float32)
    xy-=xy.mean(0,keepdims=True)
    cov=np.cov(xy.T)
    vals=np.sort(np.maximum(np.linalg.eigvalsh(cov),1e-6))
    elong=float(np.sqrt(vals[-1]/vals[0]))
    span=float(4.0*np.sqrt(vals[-1]))
    thickness=float(len(coords_yx)/max(span,1.0))
    eccentricity=float(np.sqrt(max(0.0,1.0-vals[0]/vals[-1])))
    return elong,span,thickness,eccentricity


def keep_line_like_components(
    binary: np.ndarray,
    min_area: int,
    max_area: int,
    min_span: float,
    min_elongation: float,
    max_thickness: float,
) -> tuple[np.ndarray,int]:
    bw=(binary>0).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(bw,8)
    out=np.zeros_like(bw,np.uint8)
    kept=0
    for i in range(1,n):
        area=int(stats[i,cv2.CC_STAT_AREA])
        if not (min_area<=area<=max_area):
            continue
        yy,xx=np.where(labels==i)
        elong,span,thick,ecc=component_geometry(np.column_stack([yy,xx]))
        if span>=min_span and elong>=min_elongation and thick<=max_thickness and ecc>=0.88:
            out[labels==i]=255
            kept+=1
    return out,kept


def safe_mask(mask: np.ndarray, max_fraction: float) -> tuple[np.ndarray,float,bool]:
    frac=mask_fraction(mask)
    ok=0.0 < frac <= float(max_fraction)
    return (mask if ok else np.zeros_like(mask)),frac,ok


def directional_blackhat(channel: np.ndarray, lengths=(9,15,23), angles=(0,30,60,90,120,150)) -> np.ndarray:
    responses=[]
    for L in lengths:
        for a in angles:
            k=make_line_kernel(L,a)
            responses.append(cv2.morphologyEx(channel,cv2.MORPH_BLACKHAT,k))
    return np.maximum.reduce(responses)


def detect_hair_mask(img_rgb: np.ndarray, cfg: PreprocessConfig = CFG):
    """Dark + light hair candidates, filtered by line geometry.

    Inspired by DullRazor/E-Shaver/SharpRazor principles, not a byte-for-byte reproduction.
    """
    img=ensure_rgb_u8(img_rgb)
    gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    red=img[...,0]
    blue=img[...,2]

    # Dark hairs: black-hat response in gray/red planes.
    dark_resp=np.maximum(
        directional_blackhat(gray,lengths=(9,15),angles=(0,45,90,135)),
        directional_blackhat(red,lengths=(9,15),angles=(0,45,90,135))
    )
    dark_thr=max(float(cfg.hair_abs_threshold),float(np.percentile(dark_resp,cfg.hair_percentile)))
    dark=(dark_resp>=dark_thr).astype(np.uint8)*255
    dark=cv2.morphologyEx(dark,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))

    dark_lines,dark_n=keep_line_like_components(
        dark,cfg.hair_min_area,cfg.hair_max_area,
        cfg.hair_min_span,cfg.hair_min_elongation,cfg.hair_max_thickness
    )

    # Light hair: SharpRazor-style idea B - median(B), then the same line-shape filtering.
    b_med=cv2.medianBlur(blue,3)
    white_resp=cv2.subtract(blue,b_med)
    white_thr=max(3.0,float(np.percentile(white_resp,99.3)))
    white=(white_resp>=white_thr).astype(np.uint8)*255
    white_lines,white_n=keep_line_like_components(
        white,cfg.hair_min_area,cfg.hair_max_area,
        max(cfg.hair_min_span,12.0),max(cfg.hair_min_elongation,4.0),
        cfg.hair_max_thickness
    )

    mask=cv2.bitwise_or(dark_lines,white_lines)
    if dark_n+white_n>0:
        mask=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)),iterations=1)

    safe,raw_frac,ok=safe_mask(mask,cfg.hair_max_fraction)
    return safe,{
        "raw_fraction":raw_frac,"safe":ok,
        "dark_threshold":dark_thr,"white_threshold":white_thr,
        "dark_components":dark_n,"white_components":white_n
    }


def detect_ruler_mask(img_rgb: np.ndarray, cfg: PreprocessConfig = CFG):
    """Long dark straight components, biased toward image periphery.

    SharpRazor explicitly models ruler marks separately; this is a conservative heuristic.
    """
    img=ensure_rgb_u8(img_rgb)
    red=img[...,0]
    h,w=red.shape
    resp=directional_blackhat(red,lengths=(31,51),angles=(0,45,90,135))
    thr=max(18.0,float(np.percentile(resp,99.2)))
    cand=((resp>=thr)&(red<150)).astype(np.uint8)*255
    line_mask,kept=keep_line_like_components(
        cand,8,2500,cfg.ruler_min_span,cfg.ruler_min_elongation,cfg.ruler_max_thickness
    )

    # Keep ruler-like objects near outer 1/3 OR extremely long.
    n,labels,stats,cents=cv2.connectedComponentsWithStats((line_mask>0).astype(np.uint8),8)
    out=np.zeros_like(line_mask)
    accepted=0
    for i in range(1,n):
        yy,xx=np.where(labels==i)
        _,span,_,_=component_geometry(np.column_stack([yy,xx]))
        cx,cy=cents[i]
        peripheral=(cx<w/3 or cx>2*w/3 or cy<h/3 or cy>2*h/3)
        if peripheral or span>0.45*min(h,w):
            out[labels==i]=255
            accepted+=1
    if accepted:
        out=cv2.dilate(out,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)),iterations=1)
    safe,raw_frac,ok=safe_mask(out,cfg.ruler_max_fraction)
    return safe,{"raw_fraction":raw_frac,"safe":ok,"threshold":thr,"components":accepted}


def detect_colored_ink_mask(img_rgb: np.ndarray, cfg: PreprocessConfig = CFG):
    """Blue/green/cyan/purple surgical-marker candidates from HSV + CIELAB.

    The thresholds follow the uploaded ink-marker experiment. A global area gate
    remains active because lesion pigmentation must never be removed merely for
    being dark or saturated.
    """
    img=ensure_rgb_u8(img_rgb)
    hsv=cv2.cvtColor(img,cv2.COLOR_RGB2HSV)
    lab=cv2.cvtColor(img,cv2.COLOR_RGB2LAB)
    H,S,V=cv2.split(hsv)
    a=lab[...,1]
    b=lab[...,2]

    mask_blue=((b<112)&(S>40)) | ((H>=90)&(H<=145)&(S>65))
    mask_green=((a<115)&(S>50)) | ((H>=35)&(H<=85)&(S>60))
    raw=(mask_blue|mask_green).astype(np.uint8)*255

    k3=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    raw=cv2.morphologyEx(raw,cv2.MORPH_OPEN,k3)
    raw=cv2.morphologyEx(raw,cv2.MORPH_CLOSE,k3)
    raw=cv2.dilate(raw,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)),iterations=1)

    safe,raw_frac,ok=safe_mask(raw,cfg.ink_max_fraction)
    return safe,{"raw_fraction":raw_frac,"safe":ok}

def detect_specular_mask(img_rgb: np.ndarray, cfg: PreprocessConfig = CFG):
    """Small bright, low-saturation local peaks."""
    img=ensure_rgb_u8(img_rgb)
    hsv=cv2.cvtColor(img,cv2.COLOR_RGB2HSV)
    S,V=hsv[...,1],hsv[...,2]
    top=cv2.morphologyEx(V,cv2.MORPH_TOPHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    v_thr=max(float(cfg.specular_value_min),float(np.percentile(V,99.6))-1.0)
    raw=((V>=v_thr)&(S<=cfg.specular_sat_max)&(top>=cfg.specular_tophat_min)).astype(np.uint8)*255

    n,labels,stats,_=cv2.connectedComponentsWithStats((raw>0).astype(np.uint8),8)
    keep=np.zeros_like(raw)
    max_area=max(4,int(raw.size*0.004))
    comps=0
    for i in range(1,n):
        area=int(stats[i,cv2.CC_STAT_AREA])
        if 1<=area<=max_area:
            keep[labels==i]=255
            comps+=1
    if comps:
        keep=cv2.dilate(keep,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)),iterations=1)
    safe,raw_frac,ok=safe_mask(keep,cfg.specular_max_fraction)
    return safe,{"raw_fraction":raw_frac,"safe":ok,"v_threshold":v_thr,"components":comps}


def detect_bubble_gel_mask(img_rgb: np.ndarray, cfg: PreprocessConfig = CFG):
    """Conservative bubble/gel detector.

    Candidate signal follows the uploaded experiment:
    white top-hat + black-hat -> Otsu -> closing.
    Hough-circle geometry and local edge evidence are then used as a safety gate
    so lesion texture is not inpainted simply because it reacts to morphology.
    """
    img=ensure_rgb_u8(img_rgb)
    gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    hsv=cv2.cvtColor(img,cv2.COLOR_RGB2HSV)
    S,V=hsv[...,1],hsv[...,2]

    se=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    wth=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,se)
    bth=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,se)
    artifact_signal=cv2.add(wth,bth)

    otsu_val,mask_otsu=cv2.threshold(
        artifact_signal,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU
    )
    mask_closed=cv2.morphologyEx(
        mask_otsu,cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    )

    blur=cv2.medianBlur(gray,5)
    circles=cv2.HoughCircles(
        blur,cv2.HOUGH_GRADIENT,dp=1.2,minDist=12,
        param1=90,param2=float(cfg.bubble_hough_param2),
        minRadius=int(cfg.bubble_min_radius),
        maxRadius=int(cfg.bubble_max_radius)
    )

    mask=np.zeros_like(gray)
    accepted=0
    yy,xx=np.ogrid[:gray.shape[0],:gray.shape[1]]
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)
    gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    grad=cv2.magnitude(gx,gy)

    if circles is not None:
        for x,y,r in np.round(circles[0]).astype(int):
            if not (0<=x<gray.shape[1] and 0<=y<gray.shape[0]):
                continue
            d2=(xx-x)**2+(yy-y)**2
            ring=(d2>=max(1,r-2)**2)&(d2<=(r+2)**2)
            disk=d2<=(r+1)**2
            if not np.any(ring):
                continue

            morphology_support=float(np.mean(mask_closed[ring]>0))
            edge_support=float(np.mean(grad[ring]))
            optical_support=float(np.mean((V[ring]>=205)|(S[ring]<=55)))

            if morphology_support>=0.20 and edge_support>=16.0 and optical_support>=0.30:
                mask[disk]=255
                accepted+=1

    if accepted:
        mask=cv2.dilate(
            mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)),
            iterations=1
        )

    safe,raw_frac,ok=safe_mask(mask,cfg.bubble_max_fraction)
    return safe,{
        "raw_fraction":raw_frac,
        "safe":ok,
        "circles":accepted,
        "otsu_threshold":float(otsu_val)
    }

def detect_vignette_mask(img_rgb: np.ndarray, cfg: PreprocessConfig = CFG):
    """Dark components connected to actual image borders/corners."""
    img=ensure_rgb_u8(img_rgb)
    gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    dark=(gray<=cfg.vignette_gray_max).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(dark,8)
    h,w=gray.shape
    out=np.zeros_like(gray)
    comps=0
    for i in range(1,n):
        x,y,cw,ch,area=stats[i]
        touches=(x==0 or y==0 or x+cw>=w or y+ch>=h)
        if touches:
            out[labels==i]=255
            comps+=1
    # Small dilation to include antialiased dark rim.
    if comps:
        out=cv2.dilate(out,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)),iterations=1)
    safe,raw_frac,ok=safe_mask(out,cfg.vignette_max_fraction)
    return safe,{"raw_fraction":raw_frac,"safe":ok,"components":comps}


def inpaint_rgb(img_rgb: np.ndarray, mask: np.ndarray, radius: int = 3) -> np.ndarray:
    img=ensure_rgb_u8(img_rgb)
    m=(mask>0).astype(np.uint8)*255
    if not np.any(m):
        return img.copy()
    return cv2.inpaint(img,m,float(radius),cv2.INPAINT_TELEA)


def local_median_replace(img_rgb: np.ndarray, mask: np.ndarray, ksize: int = 7, blend: float = 0.85) -> np.ndarray:
    img=ensure_rgb_u8(img_rgb)
    if not np.any(mask):
        return img.copy()
    med=cv2.medianBlur(img,ksize)
    out=img.copy()
    idx=mask>0
    mix=(1.0-blend)*img[idx].astype(np.float32)+blend*med[idx].astype(np.float32)
    out[idx]=np.clip(mix,0,255).astype(np.uint8)
    return out


def conservative_shades_of_gray(img_rgb: np.ndarray, cfg: PreprocessConfig = CFG):
    img=ensure_rgb_u8(img_rgb)
    x=img.astype(np.float32)/255.0
    p=float(cfg.sog_p)
    illum=np.mean(np.maximum(x,1e-6)**p,axis=(0,1))**(1.0/p)
    target=float(np.mean(illum))
    gains=np.clip(target/np.maximum(illum,1e-6),cfg.color_gain_min,cfg.color_gain_max)
    corrected=np.clip(x*gains[None,None,:],0,1)
    mixed=(1-cfg.color_constancy_blend)*x+cfg.color_constancy_blend*corrected
    return np.rint(mixed*255).astype(np.uint8),gains.astype(np.float32)


def correct_low_frequency_illumination(img_rgb: np.ndarray, cfg: PreprocessConfig = CFG):
    img=ensure_rgb_u8(img_rgb)
    lab=cv2.cvtColor(img,cv2.COLOR_RGB2LAB)
    L=lab[...,0].astype(np.float32)
    logL=np.log(L+1.0)
    logB=cv2.GaussianBlur(logL,(0,0),sigmaX=cfg.lowfreq_sigma,sigmaY=cfg.lowfreq_sigma)
    B=np.exp(logB)
    target=float(np.mean(B))
    gain=np.clip(target/np.maximum(B,1e-6),cfg.illumination_gain_min,cfg.illumination_gain_max)
    corr=np.clip(L*gain,0,255)
    mixed=(1-cfg.illumination_strength)*L+cfg.illumination_strength*corr
    lab[...,0]=np.rint(mixed).astype(np.uint8)
    return cv2.cvtColor(lab,cv2.COLOR_LAB2RGB),gain.astype(np.float32)


def adaptive_gamma_l(img_rgb: np.ndarray, cfg: PreprocessConfig = CFG):
    img=ensure_rgb_u8(img_rgb)
    lab=cv2.cvtColor(img,cv2.COLOR_RGB2LAB)
    L=lab[...,0]
    med=float(np.median(L))
    gamma=1.0
    mode="none"
    if med<cfg.dark_median_trigger or med>cfg.bright_median_trigger:
        x=float(np.clip(med/255.0,1e-3,0.999))
        gamma=float(np.clip(math.log(cfg.gamma_target)/math.log(x),cfg.gamma_min,cfg.gamma_max))
        lut=np.array([np.clip((i/255.0)**gamma*255.0,0,255) for i in range(256)],np.uint8)
        lab[...,0]=cv2.LUT(L,lut)
        mode="brighten" if gamma<1.0 else "darken"
    return cv2.cvtColor(lab,cv2.COLOR_LAB2RGB),mode,gamma,med


def mild_clahe_l(img_rgb: np.ndarray, cfg: PreprocessConfig = CFG):
    img=ensure_rgb_u8(img_rgb)
    lab=cv2.cvtColor(img,cv2.COLOR_RGB2LAB)
    L0=lab[...,0].copy()
    L1=cv2.createCLAHE(clipLimit=cfg.clahe_clip,tileGridSize=tuple(cfg.clahe_grid)).apply(L0)
    lab[...,0]=cv2.addWeighted(L0,1.0-cfg.clahe_blend,L1,cfg.clahe_blend,0)
    return cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)


def conservative_denoise(img_rgb: np.ndarray, cfg: PreprocessConfig = CFG):
    sigma=estimate_noise_sigma(img_rgb)
    if sigma<=cfg.noise_sigma_trigger:
        return ensure_rgb_u8(img_rgb).copy(),False,sigma
    med=cv2.medianBlur(ensure_rgb_u8(img_rgb),3)
    out=cv2.addWeighted(img_rgb,1.0-cfg.denoise_blend,med,cfg.denoise_blend,0)
    return out,True,sigma


def color_space_diagnostics(img_rgb: np.ndarray) -> tuple[Dict[str,float],str]:
    """Diagnostic only: do not change model input dimensionality.

    Alternative spaces are used internally for artifact/illumination detection;
    the final output is always RGB to remain compatible with ImageNet-pretrained encoders.
    """
    img=ensure_rgb_u8(img_rgb)
    gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    lab=cv2.cvtColor(img,cv2.COLOR_RGB2LAB)
    hsv=cv2.cvtColor(img,cv2.COLOR_RGB2HSV)
    ycc=cv2.cvtColor(img,cv2.COLOR_RGB2YCrCb)
    scores={
        "GRAY":robust_spread(gray),
        "LAB_L":robust_spread(lab[...,0]),
        "LAB_a":robust_spread(lab[...,1]),
        "LAB_b":robust_spread(lab[...,2]),
        "HSV_S":robust_spread(hsv[...,1]),
        "HSV_V":robust_spread(hsv[...,2]),
        "YCrCb_Cr":robust_spread(ycc[...,1]),
        "YCrCb_Cb":robust_spread(ycc[...,2]),
    }
    return scores,max(scores,key=scores.get)


def adaptive_preprocess(img_rgb: np.ndarray, cfg: PreprocessConfig = CFG, return_details: bool = False):
    """Final adaptive deterministic preprocessing.

    Detection decides whether a step is applied. Ground-truth masks are NEVER touched here.
    """
    raw=ensure_rgb_u8(img_rgb)

    # A) detect artifacts on raw input
    hair,hair_info=detect_hair_mask(raw,cfg)
    ruler,ruler_info=detect_ruler_mask(raw,cfg)
    ink,ink_info=detect_colored_ink_mask(raw,cfg)
    spec,spec_info=detect_specular_mask(raw,cfg)
    bubble,bubble_info=detect_bubble_gel_mask(raw,cfg)
    vignette,vignette_info=detect_vignette_mask(raw,cfg)

    masks={"hair":hair,"ruler":ruler,"ink":ink,"specular":spec,"bubble_gel":bubble,"vignette":vignette}

    # B) inpaint high-confidence occlusions in one pass
    inpaint_union=np.zeros(raw.shape[:2],np.uint8)
    for name in ("hair","ruler","ink","specular","vignette"):
        inpaint_union=cv2.bitwise_or(inpaint_union,masks[name])

    union_frac=mask_fraction(inpaint_union)
    safety_fallback=False
    if union_frac>cfg.total_inpaint_max_fraction:
        safety_fallback=True
        # Protect lesion texture: retain only highest-specificity small masks.
        inpaint_union=cv2.bitwise_or(spec,ink)
        if mask_fraction(hair)<=0.05:
            inpaint_union=cv2.bitwise_or(inpaint_union,hair)
        if mask_fraction(ruler)<=0.025:
            inpaint_union=cv2.bitwise_or(inpaint_union,ruler)
        union_frac=mask_fraction(inpaint_union)

    work=inpaint_rgb(raw,inpaint_union,cfg.inpaint_radius)

    # Bubble/gel: local median replacement is less aggressive than hallucinating texture.
    work=local_median_replace(work,bubble,ksize=7,blend=0.85)
    artifact_repaired=work.copy()

    # C) noise only if strongly indicated
    work,denoise_applied,noise_sigma=conservative_denoise(work,cfg)

    # D) extreme color cast only
    cast_before=color_cast_score(work)
    color_applied=False
    color_gains=np.ones(3,np.float32)
    if cast_before>=cfg.color_cast_trigger:
        work,color_gains=conservative_shades_of_gray(work,cfg)
        color_applied=True

    # E) low-frequency illumination/shading
    lf_before=low_frequency_cv(work,cfg.lowfreq_sigma)
    illumination_applied=False
    gmin=gmax=1.0
    if lf_before>=cfg.lowfreq_cv_trigger:
        work,igain=correct_low_frequency_illumination(work,cfg)
        illumination_applied=True
        gmin=float(igain.min());gmax=float(igain.max())

    # F) image globally too dark/bright
    work,gamma_mode,gamma_value,l_median=adaptive_gamma_l(work,cfg)

    # G) contrast, only when genuinely compressed
    lab=cv2.cvtColor(work,cv2.COLOR_RGB2LAB)
    lum_spread=robust_spread(lab[...,0])
    clahe_applied=False
    if lum_spread<cfg.low_contrast_trigger:
        work=mild_clahe_l(work,cfg)
        clahe_applied=True

    channel_scores,best_space=color_space_diagnostics(work)

    meta={
        "pipeline_version":PIPELINE_VERSION,
        "hair_applied":bool(np.any(hair)),"hair_fraction":mask_fraction(hair),
        "ruler_applied":bool(np.any(ruler)),"ruler_fraction":mask_fraction(ruler),
        "ink_applied":bool(np.any(ink)),"ink_fraction":mask_fraction(ink),
        "specular_applied":bool(np.any(spec)),"specular_fraction":mask_fraction(spec),
        "bubble_gel_applied":bool(np.any(bubble)),"bubble_gel_fraction":mask_fraction(bubble),
        "vignette_applied":bool(np.any(vignette)),"vignette_fraction":mask_fraction(vignette),
        "inpaint_union_fraction":union_frac,
        "artifact_safety_fallback":safety_fallback,

        "noise_sigma":noise_sigma,"denoise_applied":denoise_applied,

        "color_cast_before":cast_before,
        "color_constancy_applied":color_applied,
        "color_gain_r":float(color_gains[0]),"color_gain_g":float(color_gains[1]),"color_gain_b":float(color_gains[2]),

        "lowfreq_cv_before":lf_before,
        "lowfreq_cv_after":low_frequency_cv(work,cfg.lowfreq_sigma),
        "illumination_applied":illumination_applied,
        "illum_gain_min":gmin,"illum_gain_max":gmax,

        "luminance_median":l_median,
        "gamma_mode":gamma_mode,"gamma":gamma_value,

        "luminance_spread":lum_spread,
        "clahe_applied":clahe_applied,

        "best_information_space":best_space,
        "mean_abs_delta":float(np.mean(np.abs(work.astype(np.float32)-raw.astype(np.float32)))),
    }

    if return_details:
        return work,meta,{
            "masks":masks,
            "inpaint_union":inpaint_union,
            "artifact_repaired":artifact_repaired,
            "channel_scores":channel_scores,
            "hair_info":hair_info,"ruler_info":ruler_info,"ink_info":ink_info,
            "spec_info":spec_info,"bubble_info":bubble_info,"vignette_info":vignette_info,
        }
    return work


