"""Retain the existing generated ears where the tightened jaw matte clipped them."""
import json
import os

import cv2
import numpy as np
from evaluate_references import ROOT, face, read, setup


def main():
    setup()
    work=ROOT/"work"/os.environ.get("HEAD_MOTION_WORK","head_motion_turn")
    numbers=json.loads((work/"jobs.json").read_text())
    reuse_path=work/"reuse_frames.json"
    if os.environ.get("HEAD_MOTION_REUSE")=="1" and reuse_path.exists():
        reused=set(json.loads(reuse_path.read_text()))
        numbers=[n for n in numbers if n not in reused]

    gains={row["frame"]:np.array(row["bgr_gain"]) for row in
           json.loads((work/"temporal_color.json").read_text())["frames"]}
    for n in numbers:
        base=read(work/f"rendered_before_color_stabilization/frame_{n:04d}.png")
        result=read(work/f"rendered/frame_{n:04d}.png")
        detected=face(base)
        jaw=detected.landmark_set["68"][:17]
        vector=detected.landmark_set["5/68"][1]-detected.landmark_set["5/68"][0]
        span=float(np.linalg.norm(vector))
        axis=vector/span
        down=np.array([-axis[1],axis[0]])
        ears=np.zeros((720,1280),np.uint8)
        for point,sign in [(jaw[0],-1),(jaw[-1],1)]:
            center=point+sign*axis*span*0.14+down*span*0.1
            cv2.ellipse(ears,tuple(np.rint(center).astype(int)),
                         (int(span*0.28),int(span*0.46)),
                         float(np.degrees(np.arctan2(axis[1],axis[0]))),
                         0,360,255,-1)
        source_mask=cv2.imread(str(work/f"frame_{n:04d}/head_mask.png"),0)
        ears=cv2.bitwise_and(ears,source_mask)
        alpha=cv2.GaussianBlur(ears.astype(np.float32)/255,(0,0),0.8)[:,:,None]
        corrected=np.clip((base.astype(np.float32)+8)*gains[n]-8,0,255)
        output=np.rint(result*(1-alpha)+corrected*alpha).astype(np.uint8)
        cv2.imwrite(str(work/f"rendered/frame_{n:04d}.png"),output)
    print("Generated ear regions restored from the same render; no original actor ears used.")


if __name__=="__main__":
    main()
