"""Prepare standardized source and driving crops using existing local landmarks."""
import json
import sys

import cv2
from evaluate_references import ROOT, content_analyser, face, read, setup

sys.path.insert(0,str(ROOT/"work/vendor/LivePortrait"))
from src.utils.crop import crop_image


def main():
    setup()
    work=ROOT/"work/head_pose"
    work.mkdir(parents=True,exist_ok=True)
    meta={}
    for label,path in [
        ("source",ROOT/"references/IMG_3579.jpeg"),
        ("frontal",ROOT/"references/IMG_2473.jpg"),
        ("driving",ROOT/"work/trial_frames/frame_0090.png"),
    ]:
        image=read(path)
        if content_analyser.analyse_frame(image):
            raise RuntimeError("Input rejected by local check")
        detected=face(image)
        crop=crop_image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),
                        detected.landmark_set["68"],dsize=512,scale=2.3,
                        vy_ratio=-0.125,flag_do_rot=True)
        cv2.imwrite(str(work/f"{label}.png"),cv2.cvtColor(crop["img_crop"],cv2.COLOR_RGB2BGR))
        meta[label]={"M_o2c":crop["M_o2c"].tolist(),"M_c2o":crop["M_c2o"].tolist()}
    (work/"crops.json").write_text(json.dumps(meta,indent=2))
    print("Standardized source/driving head crops saved.")


if __name__=="__main__":
    main()
