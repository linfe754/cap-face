"""Publish the reviewed full-head still refinement and an auditable comparison."""
import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
selected=ROOT/"output/head_refined_dramatic_identity_collar.png"
output=ROOT/"output/full_head_frame90_v2.png"
output.write_bytes(selected.read_bytes())
original=Image.open(ROOT/"work/trial_frames/frame_0090.png").convert("RGB")
first=Image.open(ROOT/"output/full_head_frame90_v1.png").convert("RGB")
refined=Image.open(output).convert("RGB")
font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",22)

def comparison(panels,path):
    sheet=Image.new("RGB",(640*len(panels),940),"#15191e")
    draw=ImageDraw.Draw(sheet)
    for index,(title,image) in enumerate(panels):
        x=index*640
        draw.text((x+15,10),title,font=font,fill="white")
        sheet.paste(image.resize((640,360)),(x,42))
        sheet.paste(image.crop((400,130,760,580)).resize((400,500)),(x+120,422))
    sheet.save(path,quality=95)

comparison([("FIRST COMPOSITE",first),("REFINED - LOCAL RELIGHTING",refined)],
           ROOT/"output/full_head_refinement_v2.jpg")
comparison([("ORIGINAL MOVIE",original),("REFINED FULL-HEAD REPLACEMENT",refined)],
           ROOT/"output/full_head_original_vs_v2.jpg")
# Preserve complete context outside the reviewed edit area.
image=cv2.imread(str(output))
assert image.shape==(720,1280,3)
assert (image[:89]==cv2.imread(str(ROOT/"work/trial_frames/frame_0090.png"))[:89]).all()
model_sources=json.loads((ROOT/"models/head_relight/sources.json").read_text())
runs=json.loads((ROOT/"work/head_relight/relighting_runs.json").read_text())
audit={
    "selected_source":"IMG_3579.jpeg, with combined identity from IMG_3570/3578/3579",
    "target":"movie frame 90",
    "pipeline":[
        "ONNX head segmentation and local photo alignment",
        "IC-Light + Realistic Vision 5.1 local img2img relighting",
        "Local HyperSwap identity recovery within parsed face regions",
        "Original costume collar restored with new face/ear occlusion protection",
        "Localized grain and softness matching",
    ],
    "models":model_sources,
    "relighting":runs,
    "selection":"dramatic, identity recovery, costume collar",
    "alternative":"head_refined_front_dramatic_identity_collar.png",
    "offline_inference":True,
    "gpu_peak_allocated_gib":2.85,
    "separate_environment":"head_lab/pyproject.toml and head_lab/uv.lock",
    "limitations":[
        "Still-image result; no temporal validation.",
        "Source-photo pose is approximate; not a reconstructed 3D head.",
        "Lighting and facial appearance include generative interpretation.",
        "Model licenses and movie rights still need review before portfolio publication.",
    ],
}
(ROOT/"output/full_head_frame90_v2_manifest.json").write_text(json.dumps(audit,indent=2),
                                                            encoding="utf-8")
for path in [output,ROOT/"output/full_head_refinement_v2.jpg"]:
    with path.open("rb") as stream:
        print(path.name,hashlib.file_digest(stream,"sha256").hexdigest())
