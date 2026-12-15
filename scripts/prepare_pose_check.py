"""Create standardized crops to independently re-check final orientation."""
import sys

import cv2
from evaluate_references import ROOT, face, read, setup

sys.path.insert(0,str(ROOT/"work/vendor/LivePortrait"))
from src.utils.crop import crop_image

setup()
work=ROOT/"work/head_pose"
for label,path in [
    ("previous_refined",ROOT/"output/full_head_frame90_v2.png"),
    ("corrected_refined",ROOT/"output/head_refined_pose_dramatic_identity_collar.png"),
]:
    image=read(path)
    detected=face(image)
    crop=crop_image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),detected.landmark_set["68"],
                    dsize=512,scale=2.3,vy_ratio=-0.125,flag_do_rot=True)
    cv2.imwrite(str(work/f"{label}.png"),cv2.cvtColor(crop["img_crop"],cv2.COLOR_RGB2BGR))
