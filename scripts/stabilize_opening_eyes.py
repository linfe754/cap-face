"""Bounded opening-eye stabilization using only the existing generated v2 eyes."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def encode(folder, start, count, output, offset=0):
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-y", "-framerate", "24000/1001",
        "-start_number", str(start), "-i", str(folder / "frame_%04d.png"),
        "-ss", str(offset), "-i", str(ROOT / "raw/cap_trial_17s_to_23s.mp4"),
        "-map", "0:v:0", "-map", "1:a:0", "-map_chapters", "-1",
        "-frames:v", str(count), "-t", str(count * 1001 / 24000),
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output),
    ], check=True)


def main():
    output_folder = ROOT / "work/opening_eye_trial"
    closeup_folder = ROOT / "work/opening_eye_trial_comparison"
    output_folder.mkdir(parents=True, exist_ok=True)
    closeup_folder.mkdir(parents=True, exist_ok=True)
    originals = {n: cv2.imread(str(ROOT / f"work/trial_frames/frame_{n:04d}.png"))
                 for n in range(1, 145)}
    base = {n: cv2.imread(str(ROOT / f"work/motion_v2/frame_{n:04d}.png"))
            for n in range(1, 145)}
    # Source appearance is the user's generated eyes from v2, not the actor's eyes.
    anchor = 30
    eye_polygons = [
        [(193,260),(224,237),(250,240),(270,260),(268,296),(250,323),(226,338),(210,325)],
        [(350,143),(380,114),(411,96),(441,94),(464,114),(456,140),
         (426,166),(390,190),(368,196),(355,178)],
    ]
    eye_mask = np.zeros(originals[anchor].shape[:2], dtype=np.uint8)
    cv2.fillPoly(eye_mask, [np.rint(np.array(p) / 4 + [370,190]).astype(np.int32)
                            for p in eye_polygons], 255)
    # Work in a fixed local ROI, using original footage only for motion estimation.
    x0, y0, x1, y1 = 330, 130, 680, 460
    roi = np.s_[y0:y1, x0:x1]
    anchor_gray = cv2.cvtColor(originals[anchor][roi], cv2.COLOR_BGR2GRAY)
    anchor_generated = base[anchor][roi]
    anchor_mask = eye_mask[roi]
    engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    yy, xx = np.mgrid[:y1-y0, :x1-x0].astype(np.float32)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)
    records = []
    for n in range(1, 145):
        result = base[n].copy()
        strength = 0.0
        if 12 <= n <= 45:
            gray = cv2.cvtColor(originals[n][roi], cv2.COLOR_BGR2GRAY)
            flow = engine.calc(gray, anchor_gray, None)
            warped = cv2.remap(anchor_generated, xx + flow[:, :, 0],
                               yy + flow[:, :, 1], cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
            support = cv2.remap(anchor_mask, xx + flow[:, :, 0],
                                yy + flow[:, :, 1], cv2.INTER_LINEAR) > 128
            # Feather inward so eye-surround and helmet pixels remain unchanged.
            distance = cv2.distanceTransform(support.astype(np.uint8), cv2.DIST_L2, 5)
            onset = min(1.0, (n - 11) / 8)
            release = min(1.0, max(0.0, (46 - n) / 12))
            strength = onset * release
            alpha = (np.minimum(distance / 2, 1) * strength)[..., None]
            result[roi] = np.rint(base[n][roi] * (1 - alpha) + warped * alpha).astype(np.uint8)
            # Prove the experiment is limited to these eye openings.
            full_support = np.zeros(eye_mask.shape, dtype=bool)
            full_support[roi] = support
            assert np.array_equal(result[~full_support], base[n][~full_support])
        else:
            assert np.array_equal(result, base[n])
        cv2.imwrite(str(output_folder / f"frame_{n:04d}.png"), result)
        if 12 <= n <= 59:
            sheet = Image.new("RGB", (1280, 704), "#15191e")
            draw = ImageDraw.Draw(sheet)
            for x, frame, label in [
                (0, base[n], "V2 - CURRENT"),
                (640, result, "OPENING EYE STABILIZATION - TRIAL"),
            ]:
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                sheet.paste(image.crop((350,170,590,410)).resize((640,640)), (x,64))
                draw.text((x+10,15), label, font=font, fill="white")
            sheet.save(closeup_folder / f"frame_{n:04d}.png")
        records.append({"frame": n, "correction_strength": strength})
    encode(output_folder, 1, 144, ROOT / "output/cap_opening_eye_trial.mp4")
    encode(closeup_folder, 12, 48, ROOT / "output/opening_eye_trial_comparison.mp4",
           11 * 1001 / 24000)
    (ROOT / "output/opening_eye_trial_manifest.json").write_text(json.dumps({
        "baseline": "v2 (unchanged)",
        "appearance_source": "generated v2 eye openings, frame 30",
        "original_movie_used_for": "motion estimation only",
        "modified_frames": "12-45; inward-feathered eye regions only",
        "return_to_baseline": "46 onward exactly v2 before encoding",
        "limitation": "brief fixed eye expression may reduce natural eye motion",
        "frames": records,
    }, indent=2), encoding="utf-8")
    print("Trial encoded; unchanged-region and unchanged-frame assertions passed.")


if __name__ == "__main__":
    main()
