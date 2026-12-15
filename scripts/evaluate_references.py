"""Local reference evaluation using the unmodified, pinned FaceFusion backend."""
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "work/vendor/facefusion"
os.chdir(VENDOR)
sys.path.insert(0, str(VENDOR))
ort.preload_dlls(directory="")

from facefusion import content_analyser, core, logger, state_manager
from facefusion.args import apply_args
from facefusion.face_creator import average_face_identity, get_static_faces
from facefusion.processors.modules.face_swapper import core as swapper
from facefusion.program import create_program


def setup():
    args = vars(create_program().parse_args([
        "headless-run", "--processors", "face_swapper",
        "--face-swapper-model", "hyperswap_1a_256",
        "--face-detector-model", "retinaface", "--face-detector-score", "0.3",
        "--face-landmarker-model", "2dfan4",
        "--face-selector-mode", "one", "--execution-providers", "cuda",
        "--execution-thread-count", "1", "--download-providers", "github",
        "--log-level", "warn",
    ]))
    apply_args(args, state_manager.init_item)
    logger.init("warn")
    if not core.common_pre_check() or not swapper.pre_check():
        raise RuntimeError("Backend precheck failed")
    session = swapper.get_inference_pool()["face_swapper"]
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA initialization failed")


def read(path):
    image = cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB")), cv2.COLOR_RGB2BGR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return image


def face(image):
    faces = get_static_faces([image])
    if not faces:
        return None
    return max(faces, key=lambda f: np.prod(f.bounding_box[2:] - f.bounding_box[:2]))


def main():
    setup()
    target = read(ROOT / "work/trial_frames/frame_0090.png")
    if content_analyser.analyse_frame(target):
        raise RuntimeError("Input rejected by backend content check")
    target_face = face(target)
    sources = {}
    for name in ["IMG_2473.jpg", "IMG_3570.jpeg", "IMG_3577.jpeg",
                 "IMG_3578.jpeg", "IMG_3579.jpeg"]:
        image = read(ROOT / "references" / name)
        if content_analyser.analyse_frame(image):
            raise RuntimeError("Reference rejected by backend content check")
        detected = face(image)
        if detected is not None:
            sources[name] = (detected, image)
            print(name, detected.score_set, flush=True)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 23)
    candidates = [
        ("red-shirt", [sources["IMG_2473.jpg"][0]], sources["IMG_2473.jpg"][1]),
        ("new-frontal", [sources["IMG_3579.jpeg"][0]], sources["IMG_3579.jpeg"][1]),
        ("new-multi", [sources[n][0] for n in
                       ["IMG_3570.jpeg", "IMG_3578.jpeg", "IMG_3579.jpeg"]],
         sources["IMG_3579.jpeg"][1]),
    ]
    mask = cv2.imread(str(ROOT / "output/frame_0090_skin_mask.png"), 0)
    alpha = np.minimum(cv2.distanceTransform(mask, cv2.DIST_L2, 5) / 3, 1)[..., None]
    sheet = Image.new("RGB", (1440, 520), "#161a20")
    draw = ImageDraw.Draw(sheet)
    for index, (label, faces, image) in enumerate(candidates):
        identity = average_face_identity(faces)
        raw = swapper.swap_face(identity, target_face, image, target.copy())
        output = np.rint(target * (1 - alpha) + raw * alpha).astype(np.uint8)
        cv2.imwrite(str(ROOT / f"output/frame90_{label}.png"), output)
        crop = Image.fromarray(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
        crop = crop.crop((440, 295, 680, 515)).resize((480, 440))
        sheet.paste(crop, (index * 480, 60))
        draw.text((index * 480 + 15, 15), label, font=font, fill="white")
    sheet.save(ROOT / "output/reference_candidates.jpg", quality=95)
    for number in [1, 15, 30, 45, 60, 75, 90, 100, 110]:
        image = read(ROOT / f"work/trial_frames/frame_{number:04d}.png")
        detected = face(image)
        print("target", number, None if detected is None else
              (detected.score_set, detected.landmark_set["5"].tolist()), flush=True)


if __name__ == "__main__":
    main()
