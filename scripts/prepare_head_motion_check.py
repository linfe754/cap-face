"""Prepare final animation crops for pose diagnostics."""
import json
import os
import sys

import cv2
import numpy as np
from evaluate_references import ROOT, face, read, setup

sys.path.insert(0,str(ROOT/"work/vendor/LivePortrait"))
from src.utils.crop import crop_image

setup()
work=ROOT/"work"/os.environ.get("HEAD_MOTION_WORK","head_motion_pose")
numbers=json.loads((work/"jobs.json").read_text())
roll_checks=[]
for n in numbers:
    image=read(work/f"rendered/frame_{n:04d}.png")
    detected=face(image)
    actual=read(ROOT/f"work/trial_frames/frame_{n:04d}.png")
    driver=face(actual)
    angles=[]
    for item in [driver,detected]:
        vector=item.landmark_set["5/68"][1]-item.landmark_set["5/68"][0]
        angles.append(float(np.degrees(np.arctan2(vector[1],vector[0]))))
    roll_checks.append({"frame":n,"original_eye_line_angle":angles[0],
                        "result_eye_line_angle":angles[1],
                        "difference":abs(angles[0]-angles[1])})
    crop=crop_image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),detected.landmark_set["68"],
                    dsize=512,scale=2.3,vy_ratio=-0.125,flag_do_rot=True)
    cv2.imwrite(str(work/f"final_check_{n:04d}.png"),
                cv2.cvtColor(crop["img_crop"],cv2.COLOR_RGB2BGR))
(work/"roll_checks.json").write_text(json.dumps(roll_checks,indent=2))
print("Final pose-check crops ready.")
