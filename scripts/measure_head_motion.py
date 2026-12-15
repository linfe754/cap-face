"""Estimate pose for standardized crops using the local motion encoder."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"work/vendor/LivePortrait"))
from src.modules.motion_extractor import MotionExtractor
from src.utils.camera import headpose_pred_to_degree

torch.set_num_threads(4)
config=yaml.safe_load((ROOT/"work/vendor/LivePortrait/src/config/models.yaml").read_text())
model=MotionExtractor(**config["model_params"]["motion_extractor_params"])
weights=torch.load(ROOT/"models/head_pose/liveportrait/base_models/motion_extractor.pth",
                   map_location="cpu",weights_only=True)
model.load_state_dict(weights)
model.eval().cuda()

work=ROOT/"work"/os.environ.get("HEAD_MOTION_WORK","head_motion_pose")
numbers=json.loads((work/"jobs.json").read_text())
tag=os.environ.get("HEAD_MOTION_OUTPUT","full_head_pose_motion")
report=[]
with torch.inference_mode():
    for n in numbers:
        poses={}
        for label,prefix in [("driving","driving"),("result","final_check")]:
            image=cv2.imread(str(work/f"{prefix}_{n:04d}.png"))
            image=cv2.cvtColor(cv2.resize(image,(256,256)),cv2.COLOR_BGR2RGB)
            tensor=torch.from_numpy(image.astype(np.float32)/255).permute(2,0,1)[None].cuda()
            raw=model(tensor)
            poses[label]={key:float(headpose_pred_to_degree(raw[key]).item())
                          for key in ["pitch","yaw","roll"]}
        report.append({"frame":n,**poses})
yaw_errors=[abs(item["driving"]["yaw"]-item["result"]["yaw"]) for item in report]
summary={"mean_yaw_difference":float(np.mean(yaw_errors)),
         "max_yaw_difference":float(np.max(yaw_errors)),"frames":report,
         "note":"Model-based diagnostic, not ground-truth angles."}
(ROOT/f"output/{tag}_check.json").write_text(json.dumps(summary,indent=2))
print("Estimated yaw difference mean/max:",summary["mean_yaw_difference"],
      summary["max_yaw_difference"])
