"""Nearby-frame geometry test of the reviewed head still; no per-frame diffusion."""
import json
import subprocess

import cv2
import numpy as np
from evaluate_references import ROOT, content_analyser, face, read, setup
from full_head_still import parse_head
from PIL import Image, ImageDraw, ImageFont


def main():
    setup()
    numbers=list(range(84,97))
    source=read(ROOT/"output/full_head_frame90_v2.png")
    original_anchor=read(ROOT/"work/trial_frames/frame_0090.png")
    anchor=face(original_anchor)
    source_labels=parse_head(source,face(source))
    source_mask=np.isin(source_labels,list(range(1,15))+[17]).astype(np.uint8)*255
    source_mask=cv2.morphologyEx(source_mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    head_outline=np.zeros(source.shape[:2],np.uint8)
    polygon=[(454,352),(451,297),(451,248),(464,211),(486,185),(520,170),
             (560,168),(602,177),(637,201),(655,231),(662,270),(665,314),
             (664,367),(650,422),(636,458),(610,490),(580,508),(549,515),
             (514,505),(485,480),(472,448),(466,407)]
    cv2.fillPoly(head_outline,[np.array(polygon,np.int32)],255)
    head_outline=cv2.dilate(head_outline,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)))
    skin_probe=cv2.imread(str(ROOT/"output/frame_0090_skin_mask.png"),0)
    skin_probe[:370]=0
    frames={n:read(ROOT/f"work/trial_frames/frame_{n:04d}.png") for n in numbers}
    faces={}
    for n,image in frames.items():
        if content_analyser.analyse_frame(image):
            raise RuntimeError("Backend check rejected input")
        faces[n]=face(image)
        if faces[n] is None:
            raise RuntimeError(f"Face missing at {n}")
    output_folder=ROOT/"work/head_nearby"
    comparison_folder=ROOT/"work/head_nearby_comparison"
    output_folder.mkdir(parents=True,exist_ok=True)
    comparison_folder.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",22)
    report=[]
    for n,original in frames.items():
        points=faces[n].landmark_set["5/68"]
        neighbors=[i for i in [n-1,n,n+1] if i in faces]
        if len(neighbors)==3:
            points=sum(weight*faces[i].landmark_set["5/68"]
                       for weight,i in zip([0.2,0.6,0.2],neighbors))
        matrix,_=cv2.estimateAffinePartial2D(
            anchor.landmark_set["5/68"].astype(np.float32),
            points.astype(np.float32),method=cv2.LMEDS,
        )
        warped=cv2.warpAffine(source,matrix,(1280,720),flags=cv2.INTER_CUBIC)
        mask=cv2.warpAffine(source_mask,matrix,(1280,720))
        source_regions=cv2.warpAffine(source_labels,matrix,(1280,720),
                                     flags=cv2.INTER_NEAREST)
        cleanup=cv2.warpAffine(head_outline,matrix,(1280,720))
        labels=parse_head(original,faces[n])
        actual_old_head=np.isin(labels,list(range(1,15))+[17,18]).astype(np.uint8)*255
        actual_old_head=cv2.dilate(
            actual_old_head,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17))
        )
        cleanup=np.maximum(cleanup,actual_old_head)
        background=cv2.inpaint(original,cleanup,7,cv2.INPAINT_TELEA)
        alpha=cv2.GaussianBlur(mask.astype(np.float32)/255,(0,0),0.7)
        warped_anchor=cv2.warpAffine(original_anchor,matrix,(1280,720))
        probe=cv2.warpAffine(skin_probe,matrix,(1280,720))>200
        gain=np.exp(np.median(
            np.log(original[probe].astype(np.float32)+8)-
            np.log(warped_anchor[probe].astype(np.float32)+8),axis=0
        )*0.5).clip(0.9,1.1)
        warped=np.clip((warped.astype(np.float32)+8)*gain-8,0,255)
        output=np.rint(background*(1-alpha[:,:,None])+warped*alpha[:,:,None]).astype(np.uint8)
        # Restore the actual collar for each frame, protecting the user's head.
        labels=parse_head(original,faces[n])
        clothing=(labels==16).astype(np.uint8)
        clothing_alpha=np.minimum(cv2.distanceTransform(clothing,cv2.DIST_L2,5)/2,1)
        protected=np.isin(source_regions,list(range(1,14))+[17]).astype(np.uint8)
        protected=cv2.dilate(protected,np.ones((3,3),np.uint8))
        protected=cv2.GaussianBlur(protected.astype(np.float32),(0,0),0.8)
        collar_alpha=(clothing_alpha*(1-protected))[:,:,None]
        output=np.rint(output*(1-collar_alpha)+original*collar_alpha).astype(np.uint8)
        unchanged=(cleanup==0)&(alpha==0)
        assert np.array_equal(output[unchanged],original[unchanged])
        assert np.array_equal(output[:89],original[:89])
        cv2.imwrite(str(output_folder/f"frame_{n:04d}.png"),output)
        sheet=Image.new("RGB",(1280,940),"#15191e")
        draw=ImageDraw.Draw(sheet)
        for x,image,title in [(0,original,"ORIGINAL"),(640,output,"LOCAL HEAD TRACKING TEST")]:
            rgb=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            draw.text((x+15,10),title,font=font,fill="white")
            sheet.paste(rgb.resize((640,360)),(x,42))
            sheet.paste(rgb.crop((400,130,760,580)).resize((400,500)),(x+120,422))
        sheet.save(comparison_folder/f"frame_{n:04d}.png")
        report.append({"frame":n,"transform":matrix.tolist(),"lighting_gain":gain.tolist()})
    for folder,name in [(output_folder,"full_head_nearby_test.mp4"),
                         (comparison_folder,"full_head_nearby_comparison.mp4")]:
        subprocess.run([
            "ffmpeg","-v","error","-nostdin","-y","-framerate","24000/1001",
            "-start_number","84","-i",str(folder/"frame_%04d.png"),
            "-ss",str(83*1001/24000),"-i",str(ROOT/"raw/cap_trial_17s_to_23s.mp4"),
            "-map","0:v:0","-map","1:a:0","-frames:v","13","-t",str(13*1001/24000),
            "-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p",
            "-c:a","aac","-b:a","192k","-movflags","+faststart",str(ROOT/"output"/name),
        ],check=True)
    contact=Image.new("RGB",(1440,660),"#15191e")
    draw=ImageDraw.Draw(contact)
    for index,n in enumerate([84,90,96]):
        image=Image.open(output_folder/f"frame_{n:04d}.png")
        draw.text((index*480+15,10),f"FRAME {n}",font=font,fill="white")
        contact.paste(image.crop((400,130,760,580)).resize((480,600)),(index*480,50))
    contact.save(ROOT/"output/full_head_nearby_frames.jpg",quality=95)
    (ROOT/"output/full_head_nearby_manifest.json").write_text(json.dumps({
        "method":"Similarity-transform tracking of reviewed frame-90 head plate",
        "frames":report,
        "per_frame_diffusion":False,
        "limitation":"Short geometry test; fixed expression, not new head-pose synthesis.",
        "baseline":"full_head_frame90_v2.png (unchanged)",
    },indent=2),encoding="utf-8")
    print("13 nearby frames rendered; preservation assertions passed.")


if __name__=="__main__":
    main()
