"""Selective local preview; keep unclear opening and all frames after the shot cut."""
import json
import subprocess

import cv2
import numpy as np
from evaluate_references import ROOT, content_analyser, face, read, setup
from facefusion.face_creator import average_face_identity
from facefusion.processors.modules.face_swapper import core as swapper
from PIL import Image, ImageDraw, ImageFont


def encode(folder, start, count, output, audio_offset=0):
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-framerate", "24000/1001", "-start_number", str(start),
        "-i", str(folder / "frame_%04d.png"),
        "-ss", str(audio_offset), "-i", str(ROOT / "raw/cap_trial_17s_to_23s.mp4"),
        "-frames:v", str(count), "-map", "0:v:0", "-map", "1:a:0",
        "-map_chapters", "-1", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
        "-t", str(count * 1001 / 24000), "-movflags", "+faststart", str(output),
    ], check=True)


def main():
    setup()
    source_names = ["IMG_3570.jpeg", "IMG_3578.jpeg", "IMG_3579.jpeg"]
    source_faces = []
    for name in source_names:
        image = read(ROOT / "references" / name)
        if content_analyser.analyse_frame(image):
            raise RuntimeError("Reference rejected by backend content check")
        detected = face(image)
        if detected is None:
            raise RuntimeError(f"No reference face: {name}")
        source_faces.append(detected)
    identity = average_face_identity(source_faces)
    source_image = read(ROOT / "references/IMG_3579.jpeg")
    frames = {n: read(ROOT / f"work/trial_frames/frame_{n:04d}.png")
              for n in range(1, 145)}
    # Detect the known Cap-to-Thor cut near the reviewed boundary, never cross it.
    differences = {n: float(cv2.absdiff(frames[n], frames[n - 1]).mean())
                   for n in range(98, 112)}
    cut = max(differences, key=differences.get)
    if differences[cut] < 10 or cut != 103:
        raise RuntimeError(f"Unexpected shot boundary: {cut}")
    detections = {}
    for n in range(11, cut):
        if content_analyser.analyse_frame(frames[n]):
            raise RuntimeError(f"Frame {n} rejected by backend content check")
        detections[n] = face(frames[n])
    print(f"Detected Cap frames; Thor starts at {cut}.", flush=True)

    # Track actual image appearance, not the generated face, in both directions
    # from the hand-traced frame-90 skin mask.
    mask = cv2.imread(str(ROOT / "output/frame_0090_skin_mask.png"), 0)
    tracked = {90: mask}
    gray = {n: cv2.cvtColor(frames[n], cv2.COLOR_BGR2GRAY) for n in range(11, cut)}
    flow_engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    h, w = mask.shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32),
                                 np.arange(h, dtype=np.float32))

    def propagate(anchor, anchor_mask, first, last):
        masks = {anchor: anchor_mask}
        for sequence in [range(anchor - 1, first - 1, -1), range(anchor + 1, last + 1)]:
            for n in sequence:
                previous = n + 1 if n < anchor else n - 1
                flow = flow_engine.calc(gray[n], gray[previous], None)
                masks[n] = cv2.remap(
                    masks[previous], grid_x + flow[:, :, 0], grid_y + flow[:, :, 1],
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                )
        return masks

    # Additional manually traced anchor for the rolled, three-quarter head pose.
    # Coordinates were reviewed at 4x in crop (370,190)-(560,370).
    detail_polygons = [
        [(193,260),(224,237),(250,240),(270,260),(268,296),(250,323),(226,338),(210,325)],
        [(350,143),(380,114),(411,96),(441,94),(464,114),(456,140),
         (426,166),(390,190),(368,196),(355,178)],
        [(250,414),(274,381),(290,353),(292,307),(286,257),(312,252),
         (351,259),(390,259),(445,244),(503,220),(550,188),(582,165),
         (596,188),(611,226),(635,271),(653,303),(643,339),(625,385),
         (602,423),(567,465),(524,503),(472,540),(425,566),(390,552),
         (348,523),(315,493),(286,464)],
    ]
    early_mask = np.zeros_like(mask)
    polygons = [np.rint(np.array(p) / 4 + [370, 190]).astype(np.int32)
                for p in detail_polygons]
    cv2.fillPoly(early_mask, polygons, 255)
    cv2.imwrite(str(ROOT / "output/frame_0030_skin_mask_v2.png"), early_mask)
    early_track = propagate(30, early_mask, 11, 60)
    later_track = propagate(90, mask, 30, cut - 1)
    tracked = {}
    for n in range(11, cut):
        if n <= 30:
            tracked[n] = early_track[n]
        elif n < 60:
            mix = (n - 30) / 30
            tracked[n] = np.rint(
                early_track[n] * (1 - mix) + later_track[n] * mix
            ).astype(np.uint8)
        else:
            tracked[n] = later_track[n]
    out_frames = ROOT / "work/motion_v2"
    comparison_frames = ROOT / "work/motion_comparison_v2"
    zoom_frames = ROOT / "work/motion_zoom_v2"
    for folder in [out_frames, comparison_frames, zoom_frames]:
        folder.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)
    records = []
    for n, original in frames.items():
        output = original.copy()
        opacity = 0.0
        reason = "opening kept original" if n < 12 else "Thor shot kept original"
        target = detections.get(n)
        if 12 <= n < cut and target is not None:
            detector = float(target.score_set["detector"])
            landmarker = float(target.score_set["landmarker"])
            if detector >= 0.6 and landmarker >= 0.8:
                landmarks = dict(target.landmark_set)
                neighbors = [detections.get(i) for i in [n - 1, n, n + 1]]
                if all(f is not None for f in neighbors):
                    for key in ["5/68", "68"]:
                        landmarks[key] = sum(weight * f.landmark_set[key]
                                             for weight, f in zip([0.2, 0.6, 0.2],
                                                                  neighbors))
                target = target._replace(landmark_set=landmarks)
                raw = swapper.swap_face(identity, target, source_image, original.copy())
                # Preserve helmet and surroundings exactly outside tracked skin.
                support = (tracked[n] >= 200).astype(np.uint8) * 255
                distance = cv2.distanceTransform(support, cv2.DIST_L2, 5)
                opacity = min(1.0, (n - 11) / 8)
                alpha = (np.minimum(distance / 3, 1) * opacity)[..., None]
                output = np.rint(original * (1 - alpha) + raw * alpha).astype(np.uint8)
                assert np.array_equal(output[support == 0], original[support == 0])
                reason = "local swap" if opacity == 1 else "gradual swap onset"
            else:
                reason = "low confidence kept original"
        elif 12 <= n < cut:
            reason = "no face kept original"
        if n < 12 or n >= cut or opacity == 0:
            assert np.array_equal(output, original)
        cv2.imwrite(str(out_frames / f"frame_{n:04d}.png"), output)
        sheet = Image.new("RGB", (1280, 402), "#15191e")
        draw = ImageDraw.Draw(sheet)
        for x, image, title in [
            (0, original, "ORIGINAL"), (640, output, "LOCAL SWAP / ORIGINAL WHEN UNCLEAR")
        ]:
            rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            sheet.paste(rgb.resize((640, 360)), (x, 42))
            draw.text((x + 12, 8), title, font=font, fill="white")
        cv2.imwrite(str(comparison_frames / f"frame_{n:04d}.png"),
                    cv2.cvtColor(np.array(sheet), cv2.COLOR_RGB2BGR))
        if 12 <= n <= 35:
            zoom = Image.new("RGB", (1280, 704), "#15191e")
            draw = ImageDraw.Draw(zoom)
            for x, image, title in [(0, original, "ORIGINAL"), (640, output, "LOCAL SWAP")]:
                rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                crop = rgb.crop((350, 170, 590, 410)).resize((640, 640))
                zoom.paste(crop, (x, 64))
                draw.text((x + 15, 15), title, font=font, fill="white")
            zoom.save(zoom_frames / f"frame_{n:04d}.png")
        records.append({"frame": n, "action": reason, "opacity": opacity})
        if n % 12 == 0:
            print(f"Rendered {n}/144", flush=True)
    encode(out_frames, 1, 144, ROOT / "output/cap_trial_local_v2.mp4")
    encode(comparison_frames, 1, 144, ROOT / "output/cap_trial_comparison_v2.mp4")
    encode(zoom_frames, 12, 24, ROOT / "output/cap_motion_early_1s_v2.mp4",
           audio_offset=11 * 1001 / 24000)
    # Sparse frame review sheet from the actual composited sequence.
    review = Image.new("RGB", (1280, 402 * 3), "#15191e")
    for row, n in enumerate([15, 30, 45]):
        image = Image.open(comparison_frames / f"frame_{n:04d}.png")
        review.paste(image, (0, row * 402))
    review.save(ROOT / "output/motion_review_v2.jpg", quality=95)
    (ROOT / "output/motion_v2_manifest.json").write_text(json.dumps({
        "sources": source_names,
        "model": "hyperswap_1a_256",
        "backend": "decc6c9d8f8e014878624452c6e8fe208726b4ec",
        "cut_to_thor_frame": cut,
        "fps": "24000/1001",
        "tracking": "DIS optical flow from hand-traced frames 30 and 90, blended over 30 frames",
        "landmark_smoothing": "centered 3-frame weighted mean 0.2/0.6/0.2",
        "validation": "Unselected frames and pixels outside mask identical before encoding",
        "frames": records,
    }, indent=2), encoding="utf-8")
    print("Encoded previews and saved per-frame audit.", flush=True)


if __name__ == "__main__":
    main()
