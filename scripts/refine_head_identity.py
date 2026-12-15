"""Composite offline relighting and test identity recovery using local ONNX swap."""
import json
import os

import cv2
import numpy as np
from evaluate_references import ROOT, content_analyser, face, read, setup
from facefusion.face_creator import average_face_identity
from facefusion.processors.modules.face_swapper import core as swapper
from full_head_still import parse_head
from PIL import Image, ImageDraw, ImageFont


def main():
    setup()
    work=ROOT/"work"/os.environ.get("HEAD_RELIGHT_WORK","head_relight")
    tag=("_"+work.name.removeprefix("head_relight_")) if work.name!="head_relight" else ""
    geometry=json.loads((work/"geometry.json").read_text())
    x0,y0,x1,y1=geometry["crop"]
    draft_path=(work/"initial_full.png") if tag=="_pose" else ROOT/(
        "output/head_still_frontal-photo_draft.png" if tag=="_front"
        else "output/full_head_frame90_v1.png"
    )
    draft=read(draft_path)

    head=cv2.imread(str(work/"head_mask_full.png"),0)
    blend=cv2.dilate(head,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    # Permit relit collar transition directly adjacent to the neck.
    cv2.ellipse(blend,(605,505),(93,29),0,0,360,255,-1)
    alpha=cv2.GaussianBlur(blend.astype(np.float32)/255,(0,0),1.2)
    reference_faces=[]
    source=None
    for name in ["IMG_3570.jpeg","IMG_3578.jpeg","IMG_3579.jpeg"]:
        image=read(ROOT/"references"/name)
        if content_analyser.analyse_frame(image):
            raise RuntimeError("Reference rejected")
        reference_faces.append(face(image))
        source=image
    identity=average_face_identity(reference_faces)
    output_variants=[]
    report=[]
    for name in ["restrained","dramatic"]:
        relit=read(work/f"relit_{name}.png")
        relit=cv2.resize(relit,(x1-x0,y1-y0),interpolation=cv2.INTER_LANCZOS4)
        canvas=draft.copy()
        canvas[y0:y1,x0:x1]=relit
        composed=np.rint(draft*(1-alpha[:,:,None])+canvas*alpha[:,:,None]).astype(np.uint8)
        if content_analyser.analyse_frame(composed):
            raise RuntimeError("Relit input rejected")
        detected=face(composed)
        if detected is None:
            raise RuntimeError("Relit face not detected")
        raw=swapper.swap_face(identity,detected,source,composed.copy())
        labels=parse_head(composed,detected)
        skin=np.isin(labels,[1,2,3,4,5,6,10,11,12,13]).astype(np.uint8)*255
        skin=cv2.morphologyEx(skin,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        distance=cv2.distanceTransform(skin,cv2.DIST_L2,5)
        face_alpha=np.minimum(distance/3,1)[:,:,None]
        recovered=np.rint(composed*(1-face_alpha)+raw*face_alpha).astype(np.uint8)
        # Mild grain/softness match to 720p source, only inside the edited head.
        recovered=cv2.GaussianBlur(recovered,(0,0),0.25)
        rng=np.random.default_rng(90)
        grain=rng.normal(0,0.6,recovered.shape[:2])[:,:,None]
        recovered=np.clip(recovered.astype(np.float32)+grain*alpha[:,:,None],0,255)
        recovered=np.rint(draft*(1-alpha[:,:,None])+recovered*alpha[:,:,None]).astype(np.uint8)
        assert np.array_equal(recovered[alpha==0],draft[alpha==0])
        cv2.imwrite(str(ROOT/f"output/head_refined{tag}_{name}_identity.png"),recovered)
        cv2.imwrite(str(ROOT/f"output/head_refined{tag}_{name}_relight.png"),composed)
        output_variants.extend([(f"{name} relit",composed),(f"{name} + identity",recovered)])
        after=face(recovered)
        report.append({
            "variant":name,
            "identity_cosine_before":float(detected.embedding_norm@identity.embedding_norm),
            "identity_cosine_after":None if after is None else
                                    float(after.embedding_norm@identity.embedding_norm),
        })
    sheet=Image.new("RGB",(1920,690),"#15191e")
    font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",22)
    draw=ImageDraw.Draw(sheet)
    for index,(name,image) in enumerate(output_variants):
        rgb=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        draw.text((index*480+10,10),name,font=font,fill="white")
        sheet.paste(rgb.crop((400,130,760,580)).resize((480,600)),(index*480,50))
    sheet.save(work/"refined_candidates.jpg",quality=95)
    (work/"identity_recovery.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
