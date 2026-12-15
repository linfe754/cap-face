"""Local full-head still compositing with ONNX head parsing and OpenCV lighting/inpainting."""
import json

import cv2
import numpy as np
from evaluate_references import ROOT, content_analyser, face, read, setup
from facefusion import face_masker
from PIL import Image, ImageDraw, ImageFont


def parse_head(image, detected):
    x1, y1, x2, y2 = detected.bounding_box
    size = int(max(x2 - x1, y2 - y1) * 1.65)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 - (y2 - y1) * 0.08
    left, top = int(cx - size / 2), int(cy - size / 2)
    crop = cv2.warpAffine(image, np.array([[1,0,-left],[0,1,-top]], np.float32),
                         (size,size), borderMode=cv2.BORDER_REPLICATE)
    tensor = cv2.resize(crop,(512,512))[:,:,::-1].astype(np.float32) / 255
    tensor = (tensor - [0.485,0.456,0.406]) / [0.229,0.224,0.225]
    tensor = tensor.transpose(2,0,1)[None].astype(np.float32)
    labels = face_masker.forward_parse_face(tensor).argmax(0).astype(np.uint8)
    labels = cv2.resize(labels,(size,size),interpolation=cv2.INTER_NEAREST)
    labels = cv2.warpAffine(labels,np.array([[1,0,left],[0,1,top]],np.float32),
                            image.shape[1::-1],flags=cv2.INTER_NEAREST)
    return labels


def plane(image, support):
    ys, xs = np.nonzero(support)
    values = np.log(image[ys,xs].astype(np.float32) + 8)
    design = np.stack([np.ones(len(xs)), (xs-560)/150, (ys-400)/150],axis=1)
    coef = np.linalg.lstsq(design,values,rcond=None)[0]
    coef[1:] = np.clip(coef[1:],-0.35,0.35)
    yy,xx = np.mgrid[:image.shape[0],:image.shape[1]]
    grid = np.stack([np.ones_like(xx),(xx-560)/150,(yy-400)/150],axis=-1)
    return grid @ coef


def main():
    setup()
    target = read(ROOT/"work/trial_frames/frame_0090.png")
    if content_analyser.analyse_frame(target):
        raise RuntimeError("Target rejected by backend check")
    target_face = face(target)
    h,w = target.shape[:2]
    old_head = np.zeros((h,w),np.uint8)
    outline = [(454,352),(451,297),(451,248),(464,211),(486,185),(520,170),
               (560,168),(602,177),(637,201),(655,231),(662,270),(665,314),
               (664,367),(650,422),(636,458),(610,490),(580,508),(549,515),
               (514,505),(485,480),(472,448),(466,407)]
    cv2.fillPoly(old_head,[np.array(outline,np.int32)],255)
    target_skin = cv2.imread(str(ROOT/"output/frame_0090_skin_mask.png"),0)>0
    target_skin[:370] = False
    candidates = []
    report = []
    for filename,label in [("IMG_3579.jpeg","current-photo"),("IMG_2473.jpg","frontal-photo")]:
        source = read(ROOT/"references"/filename)
        if content_analyser.analyse_frame(source):
            raise RuntimeError("Source rejected by backend check")
        source_face = face(source)
        if source_face is None:
            raise RuntimeError(f"Face missing: {filename}")
        labels = parse_head(source,source_face)
        matrix,_ = cv2.estimateAffinePartial2D(
            source_face.landmark_set["5/68"].astype(np.float32),
            target_face.landmark_set["5/68"].astype(np.float32),
            method=cv2.LMEDS,
        )
        warped = cv2.warpAffine(source,matrix,(w,h),flags=cv2.INTER_CUBIC)
        warped_labels = cv2.warpAffine(labels,matrix,(w,h),flags=cv2.INTER_NEAREST)
        # Include face, ears, hair, and short neck; exclude clothing/background/hat.
        selected = np.isin(warped_labels,list(range(1,15))+[17]).astype(np.uint8)*255
        selected[520:] = 0
        count,components,stats,_ = cv2.connectedComponentsWithStats(selected)
        if count<2:
            raise RuntimeError("No head segmentation")
        selected = (components == 1+np.argmax(stats[1:,cv2.CC_STAT_AREA])).astype(np.uint8)*255
        selected = cv2.morphologyEx(selected,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        source_skin = (warped_labels == 1) & (selected > 0)
        source_light = plane(warped,source_skin)
        destination_light = plane(target,target_skin)
        gain = np.exp(np.clip(destination_light-source_light,-2.6,0.35))
        relit = np.clip((warped.astype(np.float32)+8)*gain-8,0,255).astype(np.uint8)
        overlap = target_skin & source_skin
        correction = np.clip(
            target[overlap].mean(0) / np.maximum(relit[overlap].mean(0), 1), 0.4, 1.4
        )
        relit = np.clip(relit.astype(np.float32) * correction, 0, 255).astype(np.uint8)
        neck = warped_labels == 14
        neck_shade = np.clip((520-np.arange(h)[:,None])/38,0.08,1)
        relit[neck] = np.rint(
            relit[neck] * np.broadcast_to(neck_shade,(h,w))[neck,None]
        ).astype(np.uint8)
        alpha = cv2.GaussianBlur(selected.astype(np.float32)/255,(0,0),0.8)
        # Taper neck into the original collar rather than pasting shirt pixels.
        yy = np.arange(h)[:,None]
        alpha *= np.clip((520-yy)/18,0,1)
        leftover = ((old_head>0)&(alpha<0.99)).astype(np.uint8)*255
        # Reconstruct only helmet/head pixels exposed beyond the new silhouette.
        cleanup = cv2.dilate(old_head,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)))
        background = cv2.inpaint(target,cleanup,
                                 7,cv2.INPAINT_TELEA)
        output = np.rint(background*(1-alpha[...,None])+relit*alpha[...,None]).astype(np.uint8)
        outside = (old_head == 0)&(alpha == 0)&(
            cleanup==0)
        assert np.array_equal(output[outside],target[outside])
        cv2.imwrite(str(ROOT/f"output/head_still_{label}_draft.png"),output)
        cv2.imwrite(str(ROOT/f"work/head_{label}_mask.png"),selected)
        candidates.append((label,output))
        report.append({"source":filename,"matrix":matrix.tolist(),
                       "head_pixels":int(np.count_nonzero(selected)),
                       "inpainted_pixels":int(np.count_nonzero(leftover))})
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf",22)
    sheet = Image.new("RGB",(1440,660),"#15191e")
    draw=ImageDraw.Draw(sheet)
    for index,(label,frame) in enumerate([("original",target)]+candidates):
        image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        draw.text((index*480+15,10),label,font=font,fill="white")
        sheet.paste(image.crop((370,130,750,600)).resize((480,594)),(index*480,50))
    sheet.save(ROOT/"output/head_candidates_draft.jpg",quality=95)
    chosen = candidates[0][1]
    cv2.imwrite(str(ROOT/"output/full_head_frame90_v1.png"),chosen)
    comparison = Image.new("RGB",(1280,940),"#15191e")
    draw = ImageDraw.Draw(comparison)
    for x,frame,title in [(0,target,"ORIGINAL"),(640,chosen,"LOCAL FULL-HEAD DRAFT")]:
        image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        draw.text((x+15,10),title,font=font,fill="white")
        comparison.paste(image.resize((640,360)),(x,42))
        comparison.paste(image.crop((400,130,760,580)).resize((400,500)),(x+120,422))
    comparison.save(ROOT/"output/full_head_comparison_v1.jpg",quality=95)
    (ROOT/"output/head_still_draft_manifest.json").write_text(json.dumps({
        "method":"local full-head photo composite; BiSeNet parsing, affine alignment, "
                 "log-color lighting-plane matching, OpenCV Telea helmet cleanup",
        "not_generative":True,"candidates":report,
        "limitations":"Inpainting, head silhouette, pose and collar need visual review",
    },indent=2),encoding="utf-8")
    print("Two local full-head still candidates saved.")


if __name__=="__main__":
    main()
