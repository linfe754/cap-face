"""Verify approved middle frames are unchanged when extending the preview."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
work=root/"work/head_motion_wide"
approved=root/"work/head_motion_turn"
hashes=[]
for number in range(48,97):
    name=f"frame_{number:04d}.png"
    source=approved/"rendered"/name
    target=work/"rendered"/name
    with source.open("rb") as stream:
        a=hashlib.file_digest(stream,"sha256").hexdigest()
    with target.open("rb") as stream:
        b=hashlib.file_digest(stream,"sha256").hexdigest()
    if a!=b:
        raise RuntimeError(f"Approved frame changed: {number}")
    hashes.append({"frame":number,"sha256":a})
(work/"approved_reuse_check.json").write_text(json.dumps({
    "approved_range":[48,96],"all_49_frames_identical":True,"hashes":hashes,
},indent=2))
print("All 49 approved lossless frames match exactly.")
