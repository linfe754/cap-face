"""Encode and review the short per-frame neural head-animation test."""
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/"work"/os.environ.get("HEAD_MOTION_WORK","head_motion_pose")
NUMBERS=json.loads((WORK/"jobs.json").read_text())
FIRST,LAST=NUMBERS[0],NUMBERS[-1]
COUNT=len(NUMBERS)
TAG=os.environ.get("HEAD_MOTION_OUTPUT","full_head_pose_motion")
font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",22)
# Rebuild review frames from the latest lossless renders, including postpasses.
for n in NUMBERS:
    original=Image.open(ROOT/f"work/trial_frames/frame_{n:04d}.png").convert("RGB")
    result=Image.open(WORK/f"rendered/frame_{n:04d}.png").convert("RGB")
    x0,y0,_,_=json.loads((WORK/f"frame_{n:04d}/geometry.json").read_text())["crop"]
    sheet=Image.new("RGB",(1280,940),"#15191e")
    draw=ImageDraw.Draw(sheet)
    for x,image,title in [(0,original,"ORIGINAL"),(640,result,"PER-FRAME POSE + RELIGHTING")]:
        draw.text((x+15,10),title,font=font,fill="white")
        sheet.paste(image.resize((640,360)),(x,42))
        sheet.paste(image.crop((x0+16,y0+50,x0+376,y0+500)).resize((400,500)),(x+120,422))
    sheet.save(WORK/f"comparison/frame_{n:04d}.png")

for folder,name in [(WORK/"rendered",f"{TAG}_v1.mp4"),
                     (WORK/"comparison",f"{TAG}_comparison_v1.mp4")]:
    subprocess.run([
        "ffmpeg","-v","error","-nostdin","-y","-framerate","24000/1001",
        "-start_number",str(FIRST),"-i",str(folder/"frame_%04d.png"),
        "-ss",str((FIRST-1)*1001/24000),"-i",str(ROOT/"raw/cap_trial_17s_to_23s.mp4"),
        "-map","0:v:0","-map","1:a:0","-frames:v",str(COUNT),"-t",str(COUNT*1001/24000),
        "-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p",
        "-c:a","aac","-b:a","192k","-movflags","+faststart",str(ROOT/"output"/name),
    ],check=True)
contact=Image.new("RGB",(1440,660),"#15191e")
draw=ImageDraw.Draw(contact)
for index,n in enumerate([FIRST,NUMBERS[len(NUMBERS)//2],LAST]):
    image=Image.open(WORK/f"rendered/frame_{n:04d}.png")
    draw.text((index*480+10,10),f"FRAME {n} - PER-FRAME POSE",font=font,fill="white")
    x0,y0,_,_=json.loads((WORK/f"frame_{n:04d}/geometry.json").read_text())["crop"]
    contact.paste(image.crop((x0+16,y0+50,x0+376,y0+500)).resize((480,600)),(index*480,50))
contact.save(ROOT/f"output/{TAG}_frames_v1.jpg",quality=95)
# Contact sheet containing all 13 renders for detailed eye/edge review.
all_frames=Image.new("RGB",(1200,320*((COUNT+4)//5)),"#15191e")
draw=ImageDraw.Draw(all_frames)
for index,n in enumerate(NUMBERS):
    frame=cv2.imread(str(WORK/f"rendered/frame_{n:04d}.png"))
    original=cv2.imread(str(ROOT/f"work/trial_frames/frame_{n:04d}.png"))
    assert frame.shape==(720,1280,3)
    assert np.array_equal(frame[:89],original[:89])
    assert np.array_equal(frame[:,:200],original[:,:200])
    assert np.array_equal(frame[:,950:],original[:,950:])
    x=index%5*240;y=index//5*320
    image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    x0,y0,_,_=json.loads((WORK/f"frame_{n:04d}/geometry.json").read_text())["crop"]
    all_frames.paste(image.crop((x0+16,y0+50,x0+376,y0+500)).resize((240,300)),(x,y+20))
    draw.text((x+5,y+3),str(n),fill="white")
all_frames.save(WORK/"all_frames_review.jpg",quality=95)
(ROOT/f"output/{TAG}_v1_manifest.json").write_text(json.dumps({
    "frame_range":[FIRST,LAST],"fps":"24000/1001","frames":COUNT,
    "pose":json.loads((WORK/"pose_report.json").read_text()),
    "relighting":json.loads((WORK/"relight_report.json").read_text()),
    "pipeline":"Per-frame absolute pose/expression transfer, relighting, "
               "fixed-identity recovery, frame-specific collar occlusion",
    "smoothing":"Centered 3-frame pose/expression/landmark smoothing",
    "crop":"Moving head-centered crop; shared diffusion seed",
    "local_only":True,
    "limitation":"Short near-frontal test, not validation of large head turns or longer footage",
},indent=2),encoding="utf-8")
print(f"Encoded two {COUNT}-frame videos; letterbox and distant-context preservation checks passed.")
