"""Review restoring the real costume collar in front of the relit head."""
from pathlib import Path

import cv2
import numpy as np
from evaluate_references import face, setup
from full_head_still import parse_head
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parents[1]
target=cv2.imread(str(root/"work/trial_frames/frame_0090.png"))
setup()
labels=parse_head(target,face(target))
cloth=(labels==16).astype(np.uint8)
distance=cv2.distanceTransform(cloth,cv2.DIST_L2,5)
alpha=np.minimum(distance/2,1)[:,:,None]
variants=[]
names=["head_refined_dramatic_identity","head_refined_front_dramatic_identity"]
if (root/"output/head_refined_pose_dramatic_identity.png").exists():
    names.append("head_refined_pose_dramatic_identity")
for name in names:
    image=cv2.imread(str(root/f"output/{name}.png"))
    new_labels=parse_head(image,face(image))
    face_protect=np.isin(new_labels,list(range(1,14))+[17]).astype(np.uint8)
    face_protect=cv2.dilate(face_protect,np.ones((3,3),np.uint8))
    protect=cv2.GaussianBlur(face_protect.astype(np.float32),(0,0),0.8)
    local_alpha=alpha*(1-protect[:,:,None])
    output=np.rint(image*(1-local_alpha)+target*local_alpha).astype(np.uint8)
    cv2.imwrite(str(root/f"output/{name}_collar.png"),output)
    variants.append((name,output))
sheet=Image.new("RGB",(480*len(variants),660),"#15191e")
draw=ImageDraw.Draw(sheet)
font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",22)
for i,(name,image) in enumerate(variants):
    label=["current photo + collar","frontal + collar","pose transfer + collar"][i]
    draw.text((i*480+10,10),label,font=font,fill="white")
    image=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
    sheet.paste(image.crop((400,130,760,580)).resize((480,600)),(i*480,50))
sheet.save(root/"work/head_relight/collar_candidates.jpg",quality=95)
