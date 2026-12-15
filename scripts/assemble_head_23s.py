"""Insert the deflickered full-head segment into the accepted 23-second scene."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / "raw/cap_scene_first_23s.mp4"
    capture = cv2.VideoCapture(str(source))
    frames = []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        frames.append(image)
    capture.release()
    if len(frames) != 552:
        raise RuntimeError(f"Unexpected frame count: {len(frames)}")
    # Verify the frame alignment rather than assuming that 17 seconds is integral.
    trials = {n: cv2.imread(str(ROOT / f"work/trial_frames/frame_{n:04d}.png"))
              for n in [1, 30, 90]}
    alignment = {}
    for offset in [407, 408, 409]:
        errors = []
        for n, trial in trials.items():
            delta = frames[offset + n - 1].astype(np.float32) - trial.astype(np.float32)
            errors.append(float(np.mean(delta * delta)))
        alignment[offset] = float(np.mean(errors))
    offset = min(alignment, key=alignment.get)
    if offset != 408 or alignment[offset] > 100:
        raise RuntimeError(f"Unexpected alignment: {alignment}")
    output = ROOT / "output/cap_head_23s_final.mp4"
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", "1280x720",
        "-framerate", "24000/1001", "-i", "pipe:0", "-i", str(source),
        "-map", "0:v:0", "-map", "1:a:0", "-map_chapters", "-1",
        "-frames:v", "552", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    changed = []
    try:
        for index, frame in enumerate(frames):
            trial_number = index - offset + 1
            if 12 <= trial_number <= 102:
                folder = "head_motion_deflicker/rendered" if trial_number >= 24 else "opening_eye_trial"
                frame = cv2.imread(str(
                    ROOT / f"work/{folder}/frame_{trial_number:04d}.png"
                ))
                if frame is None:
                    raise RuntimeError("Missing accepted trial frame")
                changed.append(index)
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("Final encoding failed")
    except BaseException:
        process.kill()
        process.wait()
        raise
    report = {
        "source": str(source.relative_to(ROOT)),
        "accepted_variant": "Deflickered full-head frames 24-102; accepted face-only frames 12-23",
        "full_head_trial_range": [24, 102],
        "full_head_time_range_seconds": [431 * 1001 / 24000, 510 * 1001 / 24000],
        "local_only": True,
        "limitation": "Full-head replacement covers the approved 3.3-second shot segment only.",
        "frames": len(frames),
        "fps": "24000/1001",
        "aligned_trial_start_index_zero_based": offset,
        "alignment_mse": alignment,
        "replaced_frames_zero_based": [min(changed), max(changed)],
        "replaced_frame_count": len(changed),
        "audio": "Copied original AAC audio without re-encoding",
        "unchanged_visual_content": "All decoded source frames outside replacement range",
        "note": "Final H.264 encoding recompresses the complete video.",
    }
    (ROOT / "output/cap_head_23s_final_manifest.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
