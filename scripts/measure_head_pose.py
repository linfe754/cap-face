"""Estimate pose for standardized crops using the local motion encoder."""
import json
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
report={}
with torch.inference_mode():
    for label in ["driving","source","previous_refined","corrected_refined"]:
        image=cv2.imread(str(ROOT/f"work/head_pose/{label}.png"))
        image=cv2.cvtColor(cv2.resize(image,(256,256)),cv2.COLOR_BGR2RGB)
        tensor=torch.from_numpy(image.astype(np.float32)/255).permute(2,0,1)[None].cuda()
        pose=model(tensor)
        report[label]={k:float(headpose_pred_to_degree(pose[k]).item())
                       for k in ["pitch","yaw","roll"]}
(ROOT/"work/head_pose/final_pose_check.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
