"""Reduce residual exposure/chroma flicker on finished head renders locally."""
import json
import shutil

import cv2
import numpy as np
from evaluate_references import ROOT, face, read, setup
from full_head_still import parse_head
from preserve_head_props import hammer_masks
from scipy.ndimage import gaussian_filter1d
from stabilize_head_motion_color import trimmed_mean

setup()
source=ROOT/"work/head_motion_wide"
work=ROOT/"work/head_motion_deflicker"
work.mkdir(exist_ok=True)
for filename in ["jobs.json","pose_report.json","relight_report.json"]:
    shutil.copy2(source/filename,work/filename)
for folder in ["rendered","comparison"]:
    (work/folder).mkdir(exist_ok=True)
numbers=json.loads((source/"jobs.json").read_text())
ratios=[]
images=[]
alphas=[]
originals=[]
masks=hammer_masks(ROOT,numbers)
for n in numbers:
    image=read(source/f"rendered/frame_{n:04d}.png")
    original=read(ROOT/f"work/trial_frames/frame_{n:04d}.png")
    labels=parse_head(image,face(image))
    old_labels=cv2.imread(str(source/f"frame_{n:04d}/original_labels.png"),0)
    skin=cv2.erode((labels==1).astype(np.uint8),np.ones((5,5),np.uint8))>0
    ratio=np.log(trimmed_mean(image,skin))-np.log(trimmed_mean(original,old_labels==1))
    ratios.append(ratio)
    # Final existing matte defines the support. Do not change original scene pixels.
    changed=np.max(cv2.absdiff(image,original),axis=2)>2
    support=(np.isin(labels,[1,2,3,4,5,6,7,8,9,10,11,12,13,17]) & changed).astype(np.uint8)
    alpha=np.clip(cv2.distanceTransform(support,cv2.DIST_L2,5)/5,0,1)
    alpha[:89]=0
    alpha[631:]=0
    alpha[:,:200]=0
    alpha[:,950:]=0
    if n in masks:
        alpha[masks[n]]=0
    images.append(image)
    originals.append(original)
    alphas.append(alpha[:,:,None])
    geom=work/f"frame_{n:04d}"
    geom.mkdir(exist_ok=True)
    shutil.copy2(source/f"frame_{n:04d}/geometry.json",geom/"geometry.json")
    print("Measured",n,flush=True)
ratios=np.array(ratios)
target=gaussian_filter1d(ratios,4.0,axis=0,mode="reflect")
gains=np.exp(target-ratios).clip(.85,1.18)
measured=[]
for i,n in enumerate(numbers):
    image=images[i]
    modified=(image.astype(np.float32)+8)*gains[i]-8
    result=np.rint(image*(1-alphas[i])+modified*alphas[i]).clip(0,255).astype(np.uint8)
    assert np.array_equal(result[:89],originals[i][:89])
    assert np.array_equal(result[631:],originals[i][631:])
    if n in masks:
        assert np.array_equal(result[masks[n]],image[masks[n]])
    cv2.imwrite(str(work/f"rendered/frame_{n:04d}.png"),result)
    # Identical input skin sample coordinates make the before/after metric comparable.
    labels=parse_head(image,face(image))
    skin=cv2.erode((labels==1).astype(np.uint8),np.ones((5,5),np.uint8))>0
    measured.append(np.log(trimmed_mean(result,skin))-np.log(trimmed_mean(originals[i],cv2.imread(str(source/f"frame_{n:04d}/original_labels.png"),0)==1)))
def highpass_rms(values):
    return float(np.sqrt(np.mean((values-gaussian_filter1d(values,4,axis=0,mode="reflect"))**2)))
report={"method":"Residual log head/scene color smoothing across all finished frames",
        "sigma_frames":4,"detail_frame_blending":False,"gain_limits":[.85,1.18],
        "before_highpass_log_color_rms":highpass_rms(ratios),
        "after_highpass_log_color_rms":highpass_rms(np.array(measured)),
        "frames":[{"frame":n,"bgr_gain":gains[i].tolist()} for i,n in enumerate(numbers)],
        "limitation":"Targets brightness/color flicker; does not correct changing generated shapes or neck matte."}
(work/"deflicker_report.json").write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!="frames"}),flush=True)
