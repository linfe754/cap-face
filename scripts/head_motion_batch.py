"""Prepare and render a short per-frame head-pose test using local models."""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from evaluate_references import ROOT, content_analyser, face, read, setup
from facefusion.face_creator import average_face_identity
from facefusion.processors.modules.face_swapper import core as swapper
from full_head_still import parse_head, plane
from PIL import Image, ImageDraw, ImageFont
from preserve_head_props import hammer_masks

sys.path.insert(0,str(ROOT/"work/vendor/LivePortrait"))
from src.utils.crop import crop_image

WORK=ROOT/"work"/os.environ.get("HEAD_MOTION_WORK","head_motion_pose")
NUMBERS=list(range(int(os.environ.get("HEAD_MOTION_START","84")),
                   int(os.environ.get("HEAD_MOTION_END","96"))+1))


def reuse_frames():
    path=WORK/"reuse_frames.json"
    return set(json.loads(path.read_text())) if os.environ.get("HEAD_MOTION_REUSE")=="1" and path.exists() else set()


def inputs():
    setup()
    WORK.mkdir(parents=True,exist_ok=True)
    for n in NUMBERS:
        if n in reuse_frames():
            continue
        image=read(ROOT/f"work/trial_frames/frame_{n:04d}.png")
        if content_analyser.analyse_frame(image):
            raise RuntimeError("Input rejected")
        detected=face(image)
        crop=crop_image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),detected.landmark_set["68"],
                        dsize=512,scale=2.3,vy_ratio=-0.125,flag_do_rot=True)
        cv2.imwrite(str(WORK/f"driving_{n:04d}.png"),
                    cv2.cvtColor(crop["img_crop"],cv2.COLOR_RGB2BGR))
    (WORK/"jobs.json").write_text(json.dumps(NUMBERS))
    print(f"{len(NUMBERS)} driving crops prepared.",flush=True)


def composites():
    setup()
    targets={n:read(ROOT/f"work/trial_frames/frame_{n:04d}.png") for n in NUMBERS}
    posed={n:read(WORK/f"posed_{n:04d}.png") for n in NUMBERS}
    source_faces={n:face(image) for n,image in posed.items()}
    target_faces={n:face(image) for n,image in targets.items()}
    eye_anchor=target_faces[90].landmark_set["5/68"][:2].mean(0)
    jobs=[]
    for n,target in targets.items():
        if n in reuse_frames():
            continue
        folder=WORK/f"frame_{n:04d}"
        folder.mkdir(parents=True,exist_ok=True)
        source=posed[n]
        source_face=source_faces[n]
        target_face=target_faces[n]
        if source_face is None or target_face is None:
            raise RuntimeError(f"Missing face {n}")
        if content_analyser.analyse_frame(source):
            raise RuntimeError("Generated pose rejected")
        source_points=source_face.landmark_set["5/68"]
        target_points=target_face.landmark_set["5/68"]
        if n-1 in source_faces and n+1 in source_faces:
            source_points=sum(w*source_faces[i].landmark_set["5/68"]
                              for w,i in zip([0.2,0.6,0.2],[n-1,n,n+1]))
            target_points=sum(w*target_faces[i].landmark_set["5/68"]
                              for w,i in zip([0.2,0.6,0.2],[n-1,n,n+1]))
        matrix,_=cv2.estimateAffinePartial2D(source_points.astype(np.float32),
                                             target_points.astype(np.float32),method=cv2.LMEDS)
        labels=parse_head(source,source_face)
        original_labels=parse_head(target,target_face)
        warped=cv2.warpAffine(source,matrix,(1280,720),flags=cv2.INTER_CUBIC)
        regions=cv2.warpAffine(labels,matrix,(1280,720),flags=cv2.INTER_NEAREST)
        head=np.isin(regions,list(range(1,15))+[17]).astype(np.uint8)*255
        neck_end=int(target_face.landmark_set["68"][8,1]+18)
        head[neck_end:]=0
        head[:89]=0
        head[631:]=0
        head=cv2.morphologyEx(head,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        count,components,stats,_=cv2.connectedComponentsWithStats(head)
        if count<2:
            raise RuntimeError("Head segmentation failed")
        head=(components==1+np.argmax(stats[1:,cv2.CC_STAT_AREA])).astype(np.uint8)*255
        source_skin=(regions==1)&(head>0)
        target_skin=original_labels==1
        target_skin[:int(target_face.landmark_set["5/68"][2,1])]=False
        gain=np.exp(np.clip(plane(target,target_skin)-plane(warped,source_skin),-2.6,0.35))
        relit=np.clip((warped.astype(np.float32)+8)*gain-8,0,255)
        overlap=target_skin&source_skin
        if overlap.sum()<100:
            overlap=source_skin
        ratio=np.clip(target[overlap].mean(0)/np.maximum(relit[overlap].mean(0),1),0.4,1.4)
        relit=(relit*ratio).clip(0,255)
        yy=np.arange(720)[:,None]
        neck=regions==14
        relit[neck]*=np.broadcast_to(np.clip((neck_end-yy)/38,0.08,1),
                                    (720,1280))[neck,None]
        alpha=cv2.GaussianBlur(head.astype(np.float32)/255,(0,0),0.8)
        alpha*=np.clip((neck_end-yy)/18,0,1)
        alpha[:89]=0
        alpha[631:]=0
        old=np.isin(original_labels,list(range(1,15))+[17,18]).astype(np.uint8)*255
        old=cv2.dilate(old,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)))
        old[:89]=0
        old[631:]=0
        background=cv2.inpaint(target,old,7,cv2.INPAINT_TELEA)
        composite=np.rint(background*(1-alpha[:,:,None])+relit*alpha[:,:,None]).astype(np.uint8)
        body=(original_labels==16).astype(np.uint8)*255
        # Extend matte down the unchanged armor, for conditioning only.
        body[540:632,390:900]=255
        subject=np.maximum(head,body).astype(np.float32)/255
        foreground=np.rint((composite*(1-alpha[:,:,None])+warped*alpha[:,:,None])*
                            subject[:,:,None]+127*(1-subject[:,:,None])).clip(0,255).astype(np.uint8)
        shift=np.rint(target_points[:2].mean(0)-eye_anchor).astype(int)
        x0,y0=max(0,min(832,384+int(shift[0]))),max(0,min(104,80+int(shift[1])))
        crop=(x0,y0,x0+448,y0+616)
        for name,image in [("conditioning",foreground),("initial",composite)]:
            small=image[crop[1]:crop[3],crop[0]:crop[2]]
            cv2.imwrite(str(folder/f"{name}.png"),cv2.resize(small,(512,704)))
        cv2.imwrite(str(folder/"initial_full.png"),composite)
        cv2.imwrite(str(folder/"head_mask.png"),head)
        cv2.imwrite(str(folder/"original_labels.png"),original_labels)
        (folder/"geometry.json").write_text(json.dumps({"crop":crop,"neck_end":neck_end}))
        jobs.append(str(folder))
        print("Prepared composite",n,flush=True)
    (WORK/"relight_jobs.json").write_text(json.dumps(jobs))


def finalize():
    setup()
    identities=[]
    source=None
    for name in ["IMG_3570.jpeg","IMG_3578.jpeg","IMG_3579.jpeg"]:
        source=read(ROOT/"references"/name)
        identities.append(face(source))
    identity=average_face_identity(identities)
    rendered=WORK/"rendered"
    comparisons=WORK/"comparison"
    rendered.mkdir(exist_ok=True)
    comparisons.mkdir(exist_ok=True)
    font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",22)
    report=[]
    props=hammer_masks(ROOT,NUMBERS)
    for n in NUMBERS:
        if n in reuse_frames():
            report.append({"frame":n,"reused_approved":True})
            continue
        folder=WORK/f"frame_{n:04d}"
        original=read(ROOT/f"work/trial_frames/frame_{n:04d}.png")
        initial=read(folder/"initial_full.png")
        x0,y0,x1,y1=json.loads((folder/"geometry.json").read_text())["crop"]
        relit=read(folder/"relit_dramatic.png")
        canvas=initial.copy()
        canvas[y0:y1,x0:x1]=cv2.resize(relit,(x1-x0,y1-y0),interpolation=cv2.INTER_LANCZOS4)
        mask=cv2.imread(str(folder/"head_mask.png"),0)
        blend=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        original_labels=cv2.imread(str(folder/"original_labels.png"),0)
        neck_end=json.loads((folder/"geometry.json").read_text())["neck_end"]
        rows=np.arange(720)[:,None]
        old_lower_head=np.isin(original_labels,list(range(1,15))+[17,18])
        bridge=(old_lower_head & (rows>neck_end-68) &
                (rows<neck_end+20)).astype(np.uint8)*255
        bridge=cv2.dilate(bridge,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
        canvas_face=face(canvas)
        if canvas_face is not None:
            canvas_labels=parse_head(canvas,canvas_face)
            bridge[canvas_labels==0]=0
        blend=np.maximum(blend,bridge)
        alpha=cv2.GaussianBlur(blend.astype(np.float32)/255,(0,0),1.2)
        alpha[:89]=0
        alpha[631:]=0
        composed=np.rint(initial*(1-alpha[:,:,None])+canvas*alpha[:,:,None]).astype(np.uint8)
        if content_analyser.analyse_frame(composed):
            raise RuntimeError("Relighting rejected")
        detected=face(composed)
        raw=swapper.swap_face(identity,detected,source,composed.copy())
        labels=parse_head(composed,detected)
        skin=np.isin(labels,[1,2,3,4,5,6,10,11,12,13]).astype(np.uint8)*255
        skin=cv2.morphologyEx(skin,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        face_alpha=np.minimum(cv2.distanceTransform(skin,cv2.DIST_L2,5)/3,1)[:,:,None]
        face_alpha[:89]=0
        face_alpha[631:]=0
        result=np.rint(composed*(1-face_alpha)+raw*face_alpha).astype(np.uint8)
        original_labels=cv2.imread(str(folder/"original_labels.png"),0)
        cloth=(original_labels==16).astype(np.uint8)
        cloth_alpha=np.minimum(cv2.distanceTransform(cloth,cv2.DIST_L2,5)/2,1)
        protect=np.isin(labels,list(range(1,14))+[17]).astype(np.uint8)
        protect=cv2.dilate(protect,np.ones((3,3),np.uint8))
        protect=cv2.GaussianBlur(protect.astype(np.float32),(0,0),0.8)
        collar=(cloth_alpha*(1-protect))[:,:,None]
        result=np.rint(result*(1-collar)+original*collar).astype(np.uint8)
        if n in props:
            result[props[n]]=original[props[n]]
            assert np.array_equal(result[props[n]],original[props[n]])
        assert np.array_equal(result[:89],original[:89])
        cv2.imwrite(str(rendered/f"frame_{n:04d}.png"),result)
        sheet=Image.new("RGB",(1280,940),"#15191e")
        draw=ImageDraw.Draw(sheet)
        for x,image,title in [(0,original,"ORIGINAL"),(640,result,"PER-FRAME POSE + RELIGHTING")]:
            rgb=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            draw.text((x+15,10),title,font=font,fill="white")
            sheet.paste(rgb.resize((640,360)),(x,42))
            sheet.paste(rgb.crop((x0+16,y0+50,x0+376,y0+500)).resize((400,500)),(x+120,422))
        sheet.save(comparisons/f"frame_{n:04d}.png")
        report.append({"frame":n,"per_frame_pose":True,"per_frame_relighting":True})
        print("Finalized",n,flush=True)
    (WORK/"render_report.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    phase=argparse.ArgumentParser()
    phase.add_argument("phase",choices=["inputs","composites","finalize"])
    args=phase.parse_args()
    {"inputs":inputs,"composites":composites,"finalize":finalize}[args.phase]()
