"""Composite pose-transferred portrait before local relighting."""
import json

import cv2
import numpy as np
from evaluate_references import ROOT, content_analyser, face, read, setup
from full_head_still import parse_head, plane


def main():
    setup()
    work=ROOT/"work/head_relight_pose"
    work.mkdir(parents=True,exist_ok=True)
    target=read(ROOT/"work/trial_frames/frame_0090.png")
    source=read(ROOT/"work/head_pose/source_pose_expression.png")
    if content_analyser.analyse_frame(source):
        raise RuntimeError("Pose candidate rejected")
    source_face=face(source)
    target_face=face(target)
    labels=parse_head(source,source_face)
    matrix,_=cv2.estimateAffinePartial2D(
        source_face.landmark_set["5/68"].astype(np.float32),
        target_face.landmark_set["5/68"].astype(np.float32),method=cv2.LMEDS,
    )
    warped=cv2.warpAffine(source,matrix,(1280,720),flags=cv2.INTER_CUBIC)
    regions=cv2.warpAffine(labels,matrix,(1280,720),flags=cv2.INTER_NEAREST)
    head=np.isin(regions,list(range(1,15))+[17]).astype(np.uint8)*255
    head[520:]=0
    head=cv2.morphologyEx(head,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,components,stats,_=cv2.connectedComponentsWithStats(head)
    if count<2:
        raise RuntimeError("No segmented head")
    head=(components==1+np.argmax(stats[1:,cv2.CC_STAT_AREA])).astype(np.uint8)*255
    source_skin=(regions==1)&(head>0)
    target_skin=cv2.imread(str(ROOT/"output/frame_0090_skin_mask.png"),0)>0
    target_skin[:370]=False
    gain=np.exp(np.clip(plane(target,target_skin)-plane(warped,source_skin),-2.6,0.35))
    relit=np.clip((warped.astype(np.float32)+8)*gain-8,0,255)
    overlap=target_skin&source_skin
    ratio=np.clip(target[overlap].mean(0)/np.maximum(relit[overlap].mean(0),1),0.4,1.4)
    relit=(relit*ratio).clip(0,255)
    yy=np.arange(720)[:,None]
    neck=regions==14
    relit[neck]*=np.broadcast_to(np.clip((520-yy)/38,0.08,1),(720,1280))[neck,None]
    alpha=cv2.GaussianBlur(head.astype(np.float32)/255,(0,0),0.8)
    alpha*=np.clip((520-yy)/18,0,1)
    old_labels=parse_head(target,target_face)
    old=np.isin(old_labels,list(range(1,15))+[17,18]).astype(np.uint8)*255
    old=cv2.dilate(old,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)))
    background=cv2.inpaint(target,old,7,cv2.INPAINT_TELEA)
    composite=np.rint(background*(1-alpha[:,:,None])+relit*alpha[:,:,None]).astype(np.uint8)
    cv2.imwrite(str(work/"initial_full.png"),composite)
    cv2.imwrite(str(work/"head_mask_full.png"),head)
    body=np.zeros_like(head)
    cv2.fillPoly(body,[np.array([(465,400),(440,440),(390,500),(360,632),
                                 (920,632),(880,520),(785,450),(680,405)],np.int32)],255)
    subject=np.maximum(head,body).astype(np.float32)/255
    foreground=np.rint((composite*(1-alpha[:,:,None])+warped*alpha[:,:,None])*
                        subject[:,:,None]+127*(1-subject[:,:,None])).clip(0,255).astype(np.uint8)
    crop=(384,80,832,696)
    for name,image in [("conditioning",foreground),("initial",composite),("original",target)]:
        small=image[crop[1]:crop[3],crop[0]:crop[2]]
        cv2.imwrite(str(work/f"{name}.png"),cv2.resize(small,(512,704)))
    (work/"geometry.json").write_text(json.dumps({
        "crop":crop,"size":[512,704],"source_pose_transfer":True,
        "source_transform":matrix.tolist(),
    },indent=2))
    print("Pose-corrected head composite prepared.")


if __name__=="__main__":
    main()
