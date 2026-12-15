# Experiment history

Development notes from 27-28 November 2026. Status statements describe each stage at the time; see the main README for the final status. Face replacement was accepted; full-head work stopped as an experiment.

## Local-only still preview (2026-11-27)

All image/video inference runs on the local NVIDIA GPU. No media upload, hosted
inference, or OpenAI API is used by this implementation. Setup downloads code and
weights from GitHub; after setup they are stored on disk.

Backend: FaceFusion pinned to decc6c9d8f8e014878624452c6e8fe208726b4ec.
Source: https://github.com/facefusion/facefusion
The upstream checkout is kept under work/vendor/facefusion and is not modified.
Its model cache is work/vendor/facefusion/.assets/models.

Project dependencies are managed by uv.lock; we use a headless launcher with
the existing CUDA-enabled ONNX Runtime rather than upstream's CPU runtime.
Local setup: scripts/setup-local.ps1.
Local still preview: scripts/preview-frame90.ps1.
The assistant operates these scripts for this project; the user reviews results.

Inputs: references/IMG_2473.jpg and work/trial_frames/frame_0090.png.
Initial model: hyperswap_1a_256. Detection: RetinaFace. Landmarks: 2DFAN4.
Single-face selection is appropriate for this manually chosen one-person frame.
It must not be used indiscriminately across Thor shots.

### Model terms and portfolio status

FaceFusion code identifies its license as OpenRAIL-AS; HyperSwap metadata
identifies ResearchRAIL. Some auxiliary weights (including ArcFace recognition)
carry noncommercial restrictions. Record and review the actual upstream model
terms before publishing or offering this as a commercial product. This local
experiment does not establish clearance to redistribute weights or movie footage.
The portfolio should credit upstream components and distinguish our orchestration,
masking, evaluation, and workflow from pretrained model development.

The still preview is an experiment, not evidence of temporal video quality.
Helmet preservation and matching the original lighting require visual validation.


### First result

output/frame_0090_comparison.jpg shows the original and local swap at scene scale
and in close-up. output/frame_0090_swap.png is the refined full-resolution frame.
scripts/refine_frame90.py composites only manually traced exposed facial regions;
it verifies that every pixel outside that mask is identical to the original.
The manual mask is valid only for frame 90, not the moving sequence.

Actual HyperSwap session initialization was verified with CUDAExecutionProvider
as the primary provider. CPUExecutionProvider remains available for unsupported
nodes. Model SHA-256 checksums and runtime versions are saved in
output/frame_0090_run.json by scripts/record_preview.py.

Visual review: recognizable facial changes, lighting broadly retained. A slight
smile from the source portrait remains; a more serious expression and temporal
behavior need evaluation before extending the sequence.

## Motion preview v1

scripts/evaluate_references.py compares the original portrait, IMG_3579, and a
combined identity from IMG_3570 / IMG_3578 / IMG_3579 on frame 90. The combined
new references were chosen for the motion trial after visual review. A single
fixed identity is used throughout, rather than changing reference every frame.

scripts/motion_preview.py produces the six-second selective preview and a
one-second close-up comparison. It imports the unmodified local backend, retains
its prechecks and content checks, and requires CUDA initialization.

- Frame rate: 24000/1001, 144 frames total.
- Frames 1-54 remain original.
- Frames 55-63 gradually introduce the swap; 64-102 use the full swap.
- The measured cut to Thor is frame 103; frames 103-144 remain original.
- The frame-90 exposed-skin mask is tracked backward/forward with DIS optical flow.
- Face landmarks use a centered three-frame smoothing window.
- Before encoding, runtime assertions verify unchanged pixels outside the mask
  and identical originals for all unselected frames.
- All three encoded MP4s passed complete FFmpeg decoding checks. The full
  preview has 144 frames / 6.006 seconds and the close-up 24 frames / 1.001 seconds.
- Ruff passed. All 24 close-up frames were reviewed in a contact sheet.

Outputs: output/cap_trial_local_v1.mp4, output/cap_trial_comparison_v1.mp4,
output/cap_motion_detail_1s_v1.mp4, and output/cap_motion_detail_1s_v1.gif.
Per-frame decisions are in output/motion_v1_manifest.json.

This is a conservative short preview. The earlier turned-head frames are not
yet replaced. Optical-flow mask tracking can drift on longer sequences or major
pose changes; the still-frame review does not establish absence of all flicker.
Normal H.264 compression affects pixel equality in encoded videos; preservation
assertions apply to the lossless intermediate frames.

## Motion preview v2: extend toward the beginning

scripts/motion_preview_v2.py adds a manually traced mask anchor at frame 30 for
the tilted three-quarter pose. DIS optical flow tracks the two anchors, and their
masks blend over frames 31-59 before continuing with the later anchor. The fixed
three-photo identity and smoothing from v1 are retained.

- Frames 1-11 remain original (about 0.46 seconds).
- Frames 12-18 gradually introduce the swap.
- Frames 19-102 use the full swap; full strength starts around 0.75 seconds.
- Frames 103-144 (Thor) remain original.
- Inference confidence gates remained unchanged; no frames in the extended range
  needed fallback.
- Lossless intermediates enforce exact preservation outside the selected mask.
- All three MP4s passed full decoding; the main clip retains 144 frames, audio,
  and 6.006 seconds. Ruff passed. Earlier poses and the transition to later masks
  were inspected in a contact sheet.

Files: output/cap_trial_local_v2.mp4, output/cap_trial_comparison_v2.mp4,
output/cap_motion_early_1s_v2.mp4 and .gif. Audit:
output/motion_v2_manifest.json. v1 is retained for comparison.

Current baseline: motion preview v2 (user-selected). The original-eye experiment was discarded. Opening eye-motion artifacts remain to be addressed in a future version.


## Opening-eye stabilization trial (v2 remains current)

scripts/stabilize_opening_eyes.py makes a separate, bounded experiment using
the generated v2 eye appearance from frame 30. Original footage is used solely
to estimate motion with DIS optical flow; no original-eye appearance is inserted.
The tracked patch blends in with the existing onset and blends out over frames
35-45. Frames 46 onward are exactly v2 before encoding.

This reduces independent eye reconstruction variation during the opening, at
the cost of a briefly fixed eye expression. It is a trial for visual comparison,
not a claimed complete fix or an automatic replacement of the selected v2.

Runtime assertions confirm unchanged pixels outside the selected eye regions
and unchanged frames outside 12-45. Both MP4s passed full decoding; Ruff passed.

Outputs: output/cap_opening_eye_trial.mp4,
output/opening_eye_trial_comparison.mp4 and .gif.
Per-frame correction strengths: output/opening_eye_trial_manifest.json.

## Accepted 23-second assembly (2026-11-28)

The user accepted the opening-eye stabilization trial for the full scene.
scripts/assemble_23s.py inserts its modified frames into the first 23 seconds.
Image matching at three sampled trial frames verifies an offset of 408 source
frames (zero-based), avoiding rounding of the 17-second cut.

Only source frames 419-509 use the accepted swap. All other decoded source
frames are fed unchanged to the final encoder. The final MP4 contains 552 video
frames / 23.023 seconds at 1280x720 and 24000/1001 fps.
Original AAC audio is stream-copied; the encoded audio payload SHA-256 matches
the source exactly. Full decode and Ruff checks passed.

Final: output/cap_face_23s_final.mp4.
Assembly audit: output/cap_face_23s_final_manifest.json.
v2 and trial artifacts remain available for comparison.

## Full-head still experiment (2026-11-28)

The next user-requested task replaces the helmet with the user's uncovered head,
including hair and ears. scripts/full_head_still.py uses the existing local
BiSeNet ResNet-34 ONNX parser to segment face/ears/hair/short neck from reference
photographs, then aligns five landmarks to movie frame 90 with a similarity
transform. Log-color lighting planes and a lower-face color calibration adapt
the photo to the scene. OpenCV Telea inpainting removes the old head/helmet
behind the new silhouette. The neck is shaded and tapered into the collar.

Two references were evaluated: IMG_3579.jpeg and IMG_2473.jpg. The current-photo
reference IMG_3579.jpeg was selected for the first draft. No cloud inference,
OpenAI image service, or new model download was used. This is local photo
compositing with an ONNX segmentation model, not a generative head-swap model.

Selected still: output/full_head_frame90_v1.png.
Original/result comparison: output/full_head_comparison_v1.jpg.
Diagnostics: output/head_candidates_draft.jpg and head_still_draft_manifest.json.

Visual limitations: the neck/collar join and extrapolated lighting are approximate;
the source expression/gaze are retained, and the background behind the removed
helmet is locally inpainted. This still is not a validated solution for changing
head pose over video. Pixels outside the cleanup and composite region are
verified unchanged. Ruff passed. The completed 23-second face-only video is
unchanged and remains a separate deliverable.

## Full-head refinement v2: local neural relighting (2026-11-28)

The full-head task now includes an isolated uv environment in head_lab with
PyTorch 2.6.0 cu124, Diffusers 0.27.2, and Transformers 4.36.2. The previous ONNX
environment is unchanged. See head_lab/README.md for the reproduction order.

IC-Light's official foreground-conditioned relighter was tested at strengths
0.38 and 0.55, CFG 2, 64 scheduler steps, on both the current and frontal reference
composites. It was run offline with local weight paths. The stronger pass improves
directional lighting but alters facial features, so local HyperSwap restores the
combined user identity inside parsed facial regions. The original costume collar
is restored as an occluding foreground, excluding the new face, ears, and hair.

After visual review of eight relight/identity variants, the selected still uses
IMG_3579 geometry, dramatic relighting, identity recovery, and costume collar
restoration. The frontal alternative is retained for comparison.

Selected: output/full_head_frame90_v2.png.
First composite vs refined: output/full_head_refinement_v2.jpg.
Original movie vs refined: output/full_head_original_vs_v2.jpg.
Alternative: output/head_refined_front_dramatic_identity_collar.png.
Audit: output/full_head_frame90_v2_manifest.json.
Model revisions, model cards, and SHA-256s: models/head_relight/.

Checks: CUDA inference completed, peak allocated relighting VRAM about 2.85 GiB;
head_lab's locked uv environment synchronized; all scripts/src passed Ruff;
output geometry is 1280x720; letterbox pixels and pixels beyond the local editing
support are checked unchanged; completed 23-second video's hash still matches
the delivered final.

This is the strongest reviewed still candidate so far, not a demonstrated video
pipeline. Head pose remains photo-derived, neural relighting interprets skin/hair,
and generated expression/gaze are approximate. Model identity similarity was used
as a comparative diagnostic, not a guarantee of likeness. No image/video uploads
or OpenAI inference tools were used.

## Nearby full-head tracking test

scripts/test_head_nearby.py tests frames 84-96 (13 frames, 0.542 seconds).
The reviewed head still is tracked with smoothed face-landmark similarity
transforms; this test does not independently diffuse each frame or synthesize
a changing expression. Local lighting gains are estimated from the original
footage. The actual helmet/head segmentation is removed per frame, and each
frame's original costume collar is restored with new-head occlusion protection.

An initial halo around the later helmet position was found in visual review;
per-frame helmet segmentation was added to cleanup and the test was rerendered.
Frames 84, 90, and 96 were reviewed again. Both MP4s passed complete decoding,
Ruff passed, and lossless intermediates assert unchanged letterbox/outside-edit
pixels. Selected still and completed 23-second video remain separate.

Outputs: output/full_head_nearby_frames.jpg, full_head_nearby_test.mp4,
full_head_nearby_comparison.mp4, and full_head_nearby_manifest.json.
This validates only a very small motion neighborhood. Larger turns and natural
expression changes still require a more complete head-animation method.

## Pose correction for the full-head still (2026-11-28)

The user identified that the v2 head faced a different direction from Cap.
Position/roll tracking was insufficient: the photo carried a different 3D yaw.

Local LivePortrait core models were added to the existing head_lab environment.
Official code: https://github.com/KwaiVGI/LivePortrait
Pinned code commit: 9b294b3d0536135442ea73cb01e6cb3ca7029dd3.
Public weight revision, sizes and SHA-256s are in models/head_pose/sources.json.

scripts/prepare_head_pose.py creates standardized source/driver crops using
existing ONNX landmarks and the official crop utility.
scripts/transfer_head_pose.py uses absolute driving orientation from movie
frame 90 and the official expression-transfer keypoint subset. Appearance
comes from the user's portrait; motion/pose comes from Cap. This is a neural
pose/expression transfer, not a mirrored photo or another 2D tracking pass.

The pose-transferred head then passes through scripts/prepare_posed_head.py,
IC-Light with HEAD_RELIGHT_WORK=head_relight_pose,
scripts/refine_head_identity.py, and scripts/restore_costume_collar.py.

scripts/prepare_pose_check.py and scripts/measure_head_pose.py re-estimate
orientation from standardized final crops. Model diagnostics:
- Driving yaw approximately -3.71 degrees.
- Previous refined yaw approximately +18.60 degrees.
- Corrected refined yaw approximately -5.04 degrees.
- Estimated yaw difference reduced from 22.31 to 1.33 degrees.
Pitch improved from 3.45 toward driving 10.47, ending at 6.77 degrees.
These are model estimates, not ground-truth measurements or exact gaze matching.

Selected still: output/full_head_frame90_pose_v3.png.
Original comparison: output/full_head_pose_original_v3.jpg.
Previous/corrected: output/full_head_pose_change_v3.jpg.
Audit: output/full_head_pose_v3_manifest.json.
Publication script: scripts/publish_pose_correction.py.

All script/src lint checks and locked head_lab sync passed. Letterbox/image-size
checks passed. Earlier stills, tracking test and completed face-only video remain
unchanged. The old tracking test has not been regenerated with this corrected
pose. Head orientation, gaze, expression and identity remain approximate until
the user reviews the still and a new temporal test is performed.

## Per-frame neural head motion test v1 (2026-11-28)

The corrected pose still was extended to frames 84-96 with a full local pipeline.
Unlike the earlier geometry-only preview, each frame receives an absolute
LivePortrait pose/expression transfer, IC-Light relighting, fixed-user identity
recovery, and frame-specific original costume collar occlusion.

Reproduction:
1. Main env: scripts/head_motion_batch.py inputs.
2. head_lab: scripts/transfer_head_pose_batch.py.
3. Main env: scripts/head_motion_batch.py composites.
4. head_lab: scripts/relight_head_batch.py.
5. Main env: scripts/head_motion_batch.py finalize.
6. Main env: scripts/publish_head_motion.py.
7. Pose diagnostics: prepare_head_motion_check.py (main), measure_head_motion.py (head_lab).

The source appearance feature is held constant. Pose, expression and alignment
use centered three-frame smoothing. Relighting runs at 512x704 in a moving
head-centered crop, with shared seed 112359, strength 0.55, CFG 2 and 64 steps.
These controls reduce variation but do not guarantee temporal coherence.

Output:
- output/full_head_pose_motion_v1.mp4 (13 frames, 0.542208 seconds, original audio segment).
- output/full_head_pose_motion_comparison_v1.mp4 (original vs result).
- output/full_head_pose_motion_slow_v1.gif (comparison displayed at half speed).
- output/full_head_pose_motion_frames_v1.jpg (frames 84, 90, 96).
- output/full_head_pose_motion_v1_manifest.json.
- output/full_head_pose_motion_check.json.

All 13 generated frames were inspected in a contact sheet. Model-based final yaw
diagnostics differ from the driving frames by 1.88 degrees on average, maximum
2.74 degrees. These are estimates, not ground-truth accuracy claims.
Both encoded videos passed complete decoding. Ruff and locked head_lab sync
passed. Lossless intermediates verify unchanged letterbox and distant scene
regions. Selected still and completed face-only video remain unchanged.

This is a short near-frontal experiment. Large yaw changes, longer expression
sequences and diffusion flicker remain unvalidated.

## Extended head-turn experiment (frames 48-96)

The short test was extended backward to 49 frames / 2.043708 seconds, including
a substantially tilted pose and the transition to the near-frontal pose.
The main batch scripts now accept HEAD_MOTION_WORK, HEAD_MOTION_START,
HEAD_MOTION_END, and HEAD_MOTION_OUTPUT. This test uses:
head_motion_turn / 48 / 96 / full_head_pose_turn.

After the regular local pose, relight and identity pipeline:
- A tracked original-hammer layer protects prop pixels from head cleanup.
- Gaussian smoothing of head/scene log skin-color ratios reduces exposure/chroma
  pumping, without averaging image details between frames.
- A jaw-bounded head matte, generated-ear preservation, geometric neck bridge,
  and collar occlusion reduce neck/background leakage.
- Neck shadow refinement is limited to the earlier tilted frames 48-67.
- Background inpainting runs within the visible picture, excluding black bars.

Additional scripts: preserve_head_props.py, stabilize_head_motion_color.py,
refine_turn_neck_matte.py, and preserve_turn_ears.py. Run these postpasses before
publish_head_motion.py. HEAD_NECK_END=67 selects the final targeted neck-shadow
pass. The render backup before color stabilization is retained for reproducibility.

Review caught a neck cutoff, prop-edge corruption and color flicker; these led
to the local postpasses above. The extension remains an experiment: neck/ear
matting and shadow continuity are weaker during the strongest tilt. It has not
replaced the accepted still or shorter test.

Outputs:
output/full_head_pose_turn_v1.mp4
output/full_head_pose_turn_comparison_v1.mp4
output/full_head_pose_turn_slow_v1.gif (half-speed display)
output/full_head_pose_turn_frames_v1.jpg
output/full_head_pose_turn_v1_manifest.json
output/full_head_pose_turn_check.json

Checks: full decode of both final MP4s, 49-frame count/duration/audio verification,
all script/src Ruff checks, and exact final lossless letterbox/hammer preservation.
Pose diagnostics during review gave mean/max yaw differences around 2.0/3.8
degrees and eye-line roll differences around 1.0/2.7 degrees; these are model
diagnostics, not ground-truth accuracy claims.


### Extended full-head turn: frames 24-102

A 79-frame, approximately 3.3-second local-only preview extends the approved
48-96 range earlier and through the last Cap frame before the Thor cut.
The 49 approved lossless renders were reused byte-for-byte; the hash audit is
work/head_motion_wide/approved_reuse_check.json. Only 30 added frames underwent
pose transfer, relighting, identity recovery, and finishing. Set
HEAD_MOTION_WORK=head_motion_wide, HEAD_MOTION_START=24, HEAD_MOTION_END=102,
HEAD_MOTION_REUSE=1, HEAD_MOTION_OUTPUT=full_head_pose_wide to reproduce.
reuse_frames.json identifies the protected approved range.

Outputs use the full_head_pose_wide prefix: normal and comparison MP4s,
half-speed GIF, three-frame review JPG, manifest and diagnostic JSON.
Both MP4s fully decoded; Ruff passed. Model yaw diagnostics mean/max were
2.57/5.22 degrees, not ground-truth accuracy. Letterbox/background checks passed.
The early neck/collar boundary remains visibly rough at the strongest tilt.
The first 23 trial frames are outside this preview. Existing accepted outputs
remain separate.


### Residual lighting flicker reduction

scripts/reduce_head_flicker.py creates work/head_motion_deflicker from the finished
head_motion_wide renders without modifying that baseline. It smooths log skin
color relative to the original scene over sigma=4 frames, with gains limited to
0.85-1.18. Final changed-region/semantic support preserves original scene pixels
and tracked hammer regions. It does not blend details across frames or rerun
pose/expression generation. Measured high-frequency log-color RMS decreased
from 0.0450 to 0.0125 (about 72%); this metric does not measure shape/matte flicker.
Both final and before/after MP4s decoded successfully. Outputs use
full_head_deflicker; the before/after review shows previous left, corrected right.


### Full 23-second assembly with the deflickered head segment

Run uv run python scripts/assemble_head_23s.py to build
output/cap_head_23s_final.mp4. The accepted full-head segment occupies
17.976-21.271 seconds (trial frames 24-102). Earlier accepted face-only trial
frames 12-23 remain in place; all other frames use the source scene.
This is insertion of the approved segment, not full-head conversion of every
Cap appearance. The existing face-only final is unchanged.
Verified 552 frames at 24000/1001 fps, complete MP4 decode, and exact original
AAC stream checksum. Assembly script Ruff check passed.


## Second-participant experiment (2026-11-29)

The same face-only methodology was reused with a second consenting participant's
references. Private names, photographs, personal filenames, and participant-
specific launcher scripts are omitted from the public archive.

Visual review identified an oversized lower face inherited from the actor's
geometry. A subtle image-space jaw correction was studied on one frame, then
tracked using smoothed original-face similarity transforms. The immediate
chin/neck transition deformed with the bounded correction. This was a small
proportion adjustment rather than anatomical reconstruction.

The local 23-second export passed frame-count, full decode, original-audio hash,
and bounded-region preservation checks. The original experiment outputs were
retained separately. This entry records the method and outcome without
publishing either participant's inputs or outputs.
