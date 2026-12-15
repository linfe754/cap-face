"""Use local LivePortrait absolute driving pose rather than moving a fixed pose."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"work/vendor/LivePortrait"))
from src.config.inference_config import InferenceConfig
from src.live_portrait_wrapper import LivePortraitWrapper
from src.utils.camera import get_rotation_matrix


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    work=ROOT/"work/head_pose"
    models=ROOT/"models/head_pose/liveportrait"
    config=InferenceConfig(
        checkpoint_F=str(models/"base_models/appearance_feature_extractor.pth"),
        checkpoint_M=str(models/"base_models/motion_extractor.pth"),
        checkpoint_G=str(models/"base_models/spade_generator.pth"),
        checkpoint_W=str(models/"base_models/warping_module.pth"),
        checkpoint_S=str(models/"retargeting_models/stitching_retargeting_module.pth"),
        flag_relative_motion=False,flag_stitching=False,
    )
    wrapper=LivePortraitWrapper(config)

    batch=ROOT/"work"/os.environ.get("HEAD_MOTION_WORK","head_motion_pose")
    numbers=json.loads((batch/"jobs.json").read_text())
    image=wrapper.prepare_source(np.array(Image.open(work/"source.png").convert("RGB")))
    source_info=wrapper.get_kp_info(image)
    feature=wrapper.extract_feature_3d(image)
    source_keypoints=wrapper.transform_keypoint(source_info)
    drivers={}
    for n in numbers:
        frame=np.array(Image.open(batch/f"driving_{n:04d}.png").convert("RGB"))
        drivers[n]=wrapper.get_kp_info(wrapper.prepare_source(frame))
    cache_path=batch/"reuse_frames.json"
    reused=set(json.loads(cache_path.read_text())) if os.environ.get("HEAD_MOTION_REUSE")=="1" and cache_path.exists() else set()
    previous_path=batch/"pose_report.json"
    previous={row["frame"]:row for row in json.loads(previous_path.read_text())} if previous_path.exists() else {}
    report=[]
    for n in numbers:
        if n in reused:
            report.append({**previous[n],"reused_approved":True})
            continue
        info=dict(drivers[n])
        if n-1 in drivers and n+1 in drivers:
            for key in ["pitch","yaw","roll","exp"]:
                info[key]=sum(weight*drivers[i][key]
                              for weight,i in zip([0.2,0.6,0.2],[n-1,n,n+1]))
        rotation=get_rotation_matrix(info["pitch"],info["yaw"],info["roll"])
        expression=source_info["exp"].clone()
        for index in [1,2,6,11,12,13,14,15,16,17,18,19,20]:
            expression[:,index,:]=info["exp"][:,index,:]
        expression[:,3:5,1]=info["exp"][:,3:5,1]
        expression[:,5,2]=info["exp"][:,5,2]
        expression[:,8,2]=info["exp"][:,8,2]
        expression[:,9,1:]=info["exp"][:,9,1:]
        translation=source_info["t"].clone()
        translation[...,2]=0
        keypoints=source_info["scale"]*(source_info["kp"]@rotation+expression)+translation
        decoded=wrapper.warp_decode(feature,source_keypoints,keypoints)
        pixels=wrapper.parse_output(decoded["out"])[0]
        Image.fromarray(pixels).save(batch/f"posed_{n:04d}.png")
        report.append({"frame":n,**{key:float(info[key].item())
                                   for key in ["pitch","yaw","roll"]}})
        print("Pose transferred",n,flush=True)
    (batch/"pose_report.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
