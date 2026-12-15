"""Remove neck/background leakage with a jaw-bounded head matte and neck bridge."""
import json
import os

import cv2
import numpy as np
from evaluate_references import ROOT, face, read, setup
from full_head_still import parse_head
from preserve_head_props import hammer_masks


def main():
    setup()
    work=ROOT/"work"/os.environ.get("HEAD_MOTION_WORK","head_motion_turn")
    numbers=json.loads((work/"jobs.json").read_text())
    reuse_path=work/"reuse_frames.json"
    if os.environ.get("HEAD_MOTION_REUSE")=="1" and reuse_path.exists():
        reused=set(json.loads(reuse_path.read_text()))
        numbers=[n for n in numbers if n not in reused]

    numbers=[n for n in numbers if int(os.environ.get("HEAD_NECK_START","0"))<=n
             <=int(os.environ.get("HEAD_NECK_END","99999"))]
    props=hammer_masks(ROOT,numbers)
    gains={row["frame"]:np.array(row["bgr_gain"]) for row in
           json.loads((work/"temporal_color.json").read_text())["frames"]}
    for n in numbers:
        base=read(work/f"rendered_before_color_stabilization/frame_{n:04d}.png")
        result=np.clip((base.astype(np.float32)+8)*gains[n]-8,0,255).astype(np.uint8)
        original=read(ROOT/f"work/trial_frames/frame_{n:04d}.png")
        current=face(result)
        target=face(original)
        labels=parse_head(result,current)
        old_labels=cv2.imread(str(work/f"frame_{n:04d}/original_labels.png"),0)
        jaw=current.landmark_set["68"][:17]
        above=np.zeros((720,1280),np.uint8)
        polygon=np.vstack([
            [[0,0],[1279,0],[1279,jaw[-1,1]]],
            jaw[::-1],
            [[0,jaw[0,1]]],
        ]).astype(np.int32)
        cv2.fillPoly(above,[polygon],255)
        tissue=np.isin(labels,list(range(1,14))+[17]) & (above>0)
        tissue|=np.isin(labels,[7,8])
        eye_vector=current.landmark_set["5/68"][1]-current.landmark_set["5/68"][0]
        eye_span=float(np.linalg.norm(eye_vector))
        eye_axis=eye_vector/eye_span
        eye_down=np.array([-eye_axis[1],eye_axis[0]])
        ears=np.zeros((720,1280),np.uint8)
        for point,sign in [(jaw[0],-1),(jaw[-1],1)]:
            center=point+sign*eye_axis*eye_span*0.1+eye_down*eye_span*0.08
            cv2.ellipse(ears,tuple(np.rint(center).astype(int)),
                         (int(eye_span*0.2),int(eye_span*0.4)),
                         float(np.degrees(np.arctan2(eye_axis[1],eye_axis[0]))),
                         0,360,255,-1)
        tissue|=np.isin(labels,list(range(1,15))+[17])&(ears>0)
        head=tissue.astype(np.uint8)*255
        eyes=target.landmark_set["5/68"][:2]
        axis=eyes[1]-eyes[0]
        span=float(np.linalg.norm(axis))
        axis=axis/span
        down=np.array([-axis[1],axis[0]])
        center=target.landmark_set["68"][8]+down*20
        neck_polygon=np.array([jaw[5],jaw[11],center+axis*span*0.45,
                               center-axis*span*0.45],np.float32)
        neck=np.zeros_like(head)
        cv2.fillConvexPoly(neck,np.rint(neck_polygon).astype(np.int32),255)
        foreground=np.maximum(head,neck)
        foreground[:89]=0
        foreground[631:]=0
        alpha=cv2.GaussianBlur(foreground.astype(np.float32)/255,(0,0),0.8)
        alpha[:89]=0
        alpha[631:]=0
        old_head=np.isin(old_labels,list(range(1,15))+[17,18]).astype(np.uint8)*255
        changed=(cv2.absdiff(base,original).max(2)>0).astype(np.uint8)*255
        old_face=np.zeros((720,1280),np.uint8)
        cv2.fillConvexPoly(old_face,cv2.convexHull(
            np.rint(target.landmark_set["68"]).astype(np.int32)),255)
        old_face=cv2.dilate(old_face,np.ones((7,7),np.uint8))
        cleanup=np.maximum(np.maximum(old_head,changed),old_face)
        cleanup=cv2.dilate(cleanup,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        if np.count_nonzero(cleanup)>200000:
            raise RuntimeError("Cleanup escaped the local head region")
        background=original.copy()
        # Inpaint within the visible picture only; never sample the black bars.
        background[89:631]=cv2.inpaint(original[89:631],cleanup[89:631],7,cv2.INPAINT_TELEA)
        x0,y0,x1,y1=json.loads((work/f"frame_{n:04d}/geometry.json").read_text())["crop"]
        raw=read(work/f"frame_{n:04d}/relit_dramatic.png")
        raw=cv2.resize(raw,(x1-x0,y1-y0),interpolation=cv2.INTER_LANCZOS4)
        canvas=result.copy()
        canvas[y0:y1,x0:x1]=np.clip((raw.astype(np.float32)+8)*gains[n]-8,0,255).astype(np.uint8)
        neck_only=(neck>0)&(head==0)
        color=result.copy()
        neck_color=canvas.astype(np.float32)
        rows,cols=np.mgrid[:720,:1280]
        lower_skin=(labels==1)&(rows>current.landmark_set["5/68"][2,1]+eye_span*0.25)
        skin_limit=np.median(result[lower_skin],axis=0)*0.8
        depth=(cols-jaw[8,0])*down[0]+(rows-jaw[8,1])*down[1]
        shadow=np.clip(1-np.maximum(depth,0)/60*0.6,0.25,1)
        neck_color=np.minimum(neck_color,skin_limit)*shadow[:,:,None]
        color[neck_only]=np.rint(neck_color[neck_only]).astype(np.uint8)
        output=np.rint(background*(1-alpha[:,:,None])+color*alpha[:,:,None]).astype(np.uint8)
        cloth=((old_labels==16)&(old_face==0)).astype(np.uint8)
        cloth_alpha=np.minimum(cv2.distanceTransform(cloth,cv2.DIST_L2,5)/2,1)
        protect=cv2.GaussianBlur(cv2.dilate(head,np.ones((3,3),np.uint8)).astype(np.float32)/255,
                                 (0,0),0.8)
        collar=(cloth_alpha*(1-protect))[:,:,None]
        output=np.rint(output*(1-collar)+original*collar).astype(np.uint8)
        if n in props:
            output[props[n]]=original[props[n]]
            assert np.array_equal(output[props[n]],original[props[n]])
        output[:89]=original[:89]
        output[631:]=original[631:]
        assert np.array_equal(output[:,:200],original[:,:200])
        assert np.array_equal(output[:,950:],original[:,950:])
        cv2.imwrite(str(work/f"rendered/frame_{n:04d}.png"),output)
        print(f"Neck matte {n}",flush=True)
    (work/"neck_matte_refinement.json").write_text(json.dumps({
        "method":"Jaw-bounded semantic head matte, geometric neck bridge, original collar",
        "background":"Visible-picture-only inpainting; black bars excluded",
        "prop_protection":"Original tracked hammer pixels restored exactly",
        "frames":numbers,
    },indent=2))
    print("Jaw-bounded head/neck compositing applied.")


if __name__=="__main__":
    main()
