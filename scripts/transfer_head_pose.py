"""Use local LivePortrait absolute driving pose rather than moving a fixed pose."""
import json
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
    driving=wrapper.prepare_source(np.array(Image.open(work/"driving.png").convert("RGB")))
    driver=wrapper.get_kp_info(driving)
    rotation=get_rotation_matrix(driver["pitch"],driver["yaw"],driver["roll"])
    report={"driving_pose":{k:float(driver[k].item()) for k in ["pitch","yaw","roll"]},
            "sources":[]}
    for label in ["source","frontal"]:
        image=wrapper.prepare_source(np.array(Image.open(work/f"{label}.png").convert("RGB")))
        info=wrapper.get_kp_info(image)
        feature=wrapper.extract_feature_3d(image)
        source_keypoints=wrapper.transform_keypoint(info)
        for mode in ["pose","pose_expression"]:
            expression=info["exp"].clone()
            if mode=="pose_expression":
                for index in [1,2,6,11,12,13,14,15,16,17,18,19,20]:
                    expression[:,index,:]=driver["exp"][:,index,:]
                expression[:,3:5,1]=driver["exp"][:,3:5,1]
                expression[:,5,2]=driver["exp"][:,5,2]
                expression[:,8,2]=driver["exp"][:,8,2]
                expression[:,9,1:]=driver["exp"][:,9,1:]
            translation=info["t"].clone()
            translation[...,2]=0
            keypoints=info["scale"]*(info["kp"]@rotation+expression)+translation
            decoded=wrapper.warp_decode(feature,source_keypoints,keypoints)
            pixels=wrapper.parse_output(decoded["out"])[0]
            Image.fromarray(pixels).save(work/f"{label}_{mode}.png")
        report["sources"].append({
            "source":label,"original_pose":{k:float(info[k].item()) for k in ["pitch","yaw","roll"]},
            "applied_pose":report["driving_pose"],
        })
    (work/"pose_transfer.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
