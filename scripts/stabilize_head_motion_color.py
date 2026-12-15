"""Smooth only per-frame head exposure/chroma relative to the original scene."""
import json
import os

import cv2
import numpy as np
from evaluate_references import ROOT, face, read, setup
from full_head_still import parse_head
from preserve_head_props import hammer_masks
from scipy.ndimage import gaussian_filter1d


def trimmed_mean(image,mask):
    pixels=image[mask].astype(np.float32)+8
    if len(pixels)<100:
        raise RuntimeError("Insufficient skin samples")
    low,high=np.percentile(pixels,[10,90],axis=0)
    return np.clip(pixels,low,high).mean(0)


def main():
    setup()
    work=ROOT/"work"/os.environ.get("HEAD_MOTION_WORK","head_motion_turn")
    numbers=json.loads((work/"jobs.json").read_text())
    reuse_path=work/"reuse_frames.json"
    reused=set(json.loads(reuse_path.read_text())) if os.environ.get("HEAD_MOTION_REUSE")=="1" and reuse_path.exists() else set()
    old_color=work/"temporal_color.json"
    old_records={row["frame"]:row for row in json.loads(old_color.read_text())["frames"]} if old_color.exists() else {}
    records=[]
    parsed={}
    ratios=[]
    images={}
    originals={}
    masks=hammer_masks(ROOT,numbers)
    backup=work/"rendered_before_color_stabilization"
    backup.mkdir(exist_ok=True)
    for n in numbers:
        image=read(work/f"rendered/frame_{n:04d}.png")
        original=read(ROOT/f"work/trial_frames/frame_{n:04d}.png")
        if n not in reused:
            cv2.imwrite(str(backup/f"frame_{n:04d}.png"),image)
        labels=parse_head(image,face(image))
        old_labels=cv2.imread(str(work/f"frame_{n:04d}/original_labels.png"),0)
        new_skin=cv2.erode((labels==1).astype(np.uint8),np.ones((3,3),np.uint8))>0
        old_skin=old_labels==1
        ratio=np.log(trimmed_mean(image,new_skin))-np.log(trimmed_mean(original,old_skin))
        ratios.append(ratio)
        parsed[n]=labels
        images[n]=image
        originals[n]=original
    ratios=np.array(ratios)
    smoothed=gaussian_filter1d(ratios,1.5,axis=0,mode="nearest",truncate=2.0)
    for index,n in enumerate(numbers):
        if n in reused:
            records.append({**old_records[n],"reused_approved":True})
            continue
        gain=np.exp(smoothed[index]-ratios[index]).clip(0.8,1.25)
        labels=parsed[n]
        support=np.isin(labels,list(range(1,15))+[17]).astype(np.uint8)*255
        support[:89]=0
        support[631:]=0
        alpha=np.minimum(cv2.distanceTransform(support,cv2.DIST_L2,5)/3,1)[:,:,None]
        modified=np.clip((images[n].astype(np.float32)+8)*gain-8,0,255)
        result=np.rint(images[n]*(1-alpha)+modified*alpha).astype(np.uint8)
        if n in masks:
            result[masks[n]]=originals[n][masks[n]]
            assert np.array_equal(result[masks[n]],originals[n][masks[n]])
        assert np.array_equal(result[:89],originals[n][:89])
        cv2.imwrite(str(work/f"rendered/frame_{n:04d}.png"),result)
        records.append({"frame":n,"bgr_gain":gain.tolist()})
    (work/"temporal_color.json").write_text(json.dumps({
        "method":"Gaussian smoothing of log head/scene skin-color ratio",
        "sigma_frames":1.5,"gain_limits":[0.8,1.25],
        "spatial_image_blending":False,"original_hammer_protected":True,
        "frames":records,
    },indent=2))
    print("Exposure/chroma stabilized; image detail and hammer preservation retained.")


if __name__=="__main__":
    main()
