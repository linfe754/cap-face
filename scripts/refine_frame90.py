"""Frame-specific helmet preservation and review sheet; not a video tracking mask."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def main():
    original = cv2.imread(str(ROOT / "work/trial_frames/frame_0090.png"))
    swapped = cv2.imread(str(ROOT / "output/frame_0090_swap_raw.png"))
    if original is None or swapped is None or original.shape != swapped.shape:
        raise ValueError("Missing or mismatched input frames")
    # Hand-traced exposed skin regions for this frame only. Helmet remains original.
    polygons = [
        [(497, 334), (512, 325), (531, 323), (548, 326), (549, 342),
         (541, 355), (520, 364), (504, 360), (496, 349)],
        [(588, 326), (607, 316), (624, 315), (636, 322), (638, 337),
         (632, 350), (617, 355), (600, 351), (589, 342)],
        [(480, 392), (501, 389), (526, 380), (546, 366), (558, 357),
         (568, 361), (585, 378), (602, 382), (633, 383), (648, 380),
         (646, 416), (634, 446), (610, 479), (580, 497), (547, 499),
         (523, 486), (504, 463), (492, 439)],
    ]
    mask = np.zeros(original.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(p, dtype=np.int32) for p in polygons], 255)
    # Feather inward only: no edits outside the manually selected skin.
    alpha = np.minimum(cv2.distanceTransform(mask, cv2.DIST_L2, 5) / 3, 1)[..., None]
    refined = np.rint(original * (1 - alpha) + swapped * alpha).astype(np.uint8)
    assert np.array_equal(refined[mask == 0], original[mask == 0])
    cv2.imwrite(str(ROOT / "output/frame_0090_swap.png"), refined)
    cv2.imwrite(str(ROOT / "output/frame_0090_skin_mask.png"), mask)
    before = Image.fromarray(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    after = Image.fromarray(cv2.cvtColor(refined, cv2.COLOR_BGR2RGB))
    sheet = Image.new("RGB", (1280, 890), "#15191e")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 23)
    for x, frame, title in [(0, before, "ORIGINAL"), (640, after, "LOCAL SWAP - FIRST DRAFT")]:
        draw.text((x + 18, 10), title, font=font, fill="white")
        sheet.paste(frame.resize((640, 360), Image.Resampling.LANCZOS), (x, 42))
        detail = frame.crop((440, 295, 680, 515)).resize((480, 440), Image.Resampling.LANCZOS)
        sheet.paste(detail, (x + 80, 422))
    sheet.save(ROOT / "output/frame_0090_comparison.jpg", quality=95)
    print("Saved refined frame and comparison; pixels outside the skin mask are unchanged.")


if __name__ == "__main__":
    main()
