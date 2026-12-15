"""Prepare local IC-Light conditioning without uploading any media."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parents[1]
work=ROOT/"work/head_relight_front"
work.mkdir(parents=True,exist_ok=True)
target=cv2.imread(str(ROOT/"work/trial_frames/frame_0090.png"))
draft=cv2.imread(str(ROOT/"output/head_still_frontal-photo_draft.png"))
meta=json.loads((ROOT/"output/head_still_draft_manifest.json").read_text())
matrix=np.array(meta["candidates"][1]["matrix"],np.float32)
source=np.array(ImageOps.exif_transpose(Image.open(ROOT/"references/IMG_2473.jpg")).convert("RGB"))
source=cv2.cvtColor(source,cv2.COLOR_RGB2BGR)
warped=cv2.warpAffine(source,matrix,(1280,720),flags=cv2.INTER_CUBIC)
head=cv2.imread(str(ROOT/"work/head_frontal-photo_mask.png"),0)
alpha=cv2.GaussianBlur(head.astype(np.float32)/255,(0,0),0.7)
body=np.zeros_like(head)
cv2.fillPoly(body,[np.array([(465,400),(440,440),(390,500),(360,632),
                             (920,632),(880,520),(785,450),(680,405)],np.int32)],255)
foreground=(draft*(1-alpha[:,:,None])+warped*alpha[:,:,None]).astype(np.uint8)
subject=np.maximum(head,body).astype(np.float32)/255
foreground=np.rint(foreground*subject[:,:,None]+127*(1-subject[:,:,None])).astype(np.uint8)
crop=(384,80,832,696)
for name,image in [("conditioning",foreground),("initial",draft),("original",target)]:
    image=image[crop[1]:crop[3],crop[0]:crop[2]]
    image=cv2.resize(image,(512,704),interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(str(work/f"{name}.png"),image)
cv2.imwrite(str(work/"head_mask_full.png"),head)
(work/"geometry.json").write_text(json.dumps({"crop":crop,"size":[512,704]}))
print("Prepared local relighting inputs.")
