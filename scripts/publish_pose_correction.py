"""Save the pose-corrected still and direct visual comparisons."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
output=ROOT/"output/full_head_frame90_pose_v3.png"
output.write_bytes((ROOT/"output/head_refined_pose_dramatic_identity_collar.png").read_bytes())
original=Image.open(ROOT/"work/trial_frames/frame_0090.png").convert("RGB")
previous=Image.open(ROOT/"output/full_head_frame90_v2.png").convert("RGB")
corrected=Image.open(output).convert("RGB")
font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",22)
for panels,name in [
    ([("ORIGINAL MOVIE",original),("POSE-CORRECTED HEAD",corrected)],
     "full_head_pose_original_v3.jpg"),
    ([("PREVIOUS DIRECTION",previous),("CORRECTED DIRECTION",corrected)],
     "full_head_pose_change_v3.jpg"),
]:
    sheet=Image.new("RGB",(1280,940),"#15191e")
    draw=ImageDraw.Draw(sheet)
    for index,(title,image) in enumerate(panels):
        x=index*640
        draw.text((x+15,10),title,font=font,fill="white")
        sheet.paste(image.resize((640,360)),(x,42))
        sheet.paste(image.crop((400,130,760,580)).resize((400,500)),(x+120,422))
    sheet.save(ROOT/"output"/name,quality=95)
frame=cv2.imread(str(output))
assert frame.shape==(720,1280,3)
anchor=cv2.imread(str(ROOT/"work/trial_frames/frame_0090.png"))
assert np.array_equal(frame[:89],anchor[:89])
pose=json.loads((ROOT/"work/head_pose/final_pose_check.json").read_text())
yaw_before=abs(pose["previous_refined"]["yaw"]-pose["driving"]["yaw"])
yaw_after=abs(pose["corrected_refined"]["yaw"]-pose["driving"]["yaw"])
if yaw_after>=yaw_before or yaw_after>5:
    raise RuntimeError("Pose check did not improve")
(ROOT/"output/full_head_pose_v3_manifest.json").write_text(json.dumps({
    "local_only":True,
    "pipeline":[
        "FaceFusion landmarks and official LivePortrait standardized crops",
        "LivePortrait absolute driving pose/expression transfer from frame 90",
        "ONNX head parsing and full-head composition",
        "IC-Light local relighting",
        "Local HyperSwap identity recovery and original costume collar occlusion",
    ],
    "liveportrait_code_revision":"9b294b3d0536135442ea73cb01e6cb3ca7029dd3",
    "weights":json.loads((ROOT/"models/head_pose/sources.json").read_text()),
    "pose_check":pose,
    "estimated_yaw_error_before_degrees":yaw_before,
    "estimated_yaw_error_after_degrees":yaw_after,
    "limitation":"Pose estimates are model diagnostics, not ground-truth angles. "
                 "Pitch, gaze, expression and likeness remain approximate. Still only.",
    "previous_still_and_video":"unchanged",
},indent=2),encoding="utf-8")
print(f"Estimated yaw error: {yaw_before:.2f} -> {yaw_after:.2f} degrees.")
