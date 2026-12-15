# Third-party code and model notices

This archive integrates pretrained components; it does not claim model authorship.
No upstream model weights or vendor checkouts are bundled.

## IC-Light adaptation

scripts/relight_head_local.py and scripts/relight_head_batch.py adapt the
foreground-conditioned relighting approach and pipeline construction from the
official IC-Light demo by lllyasviel and contributors:
https://github.com/lllyasviel/IC-Light

The local adaptations remove the interactive UI, load local checkpoints, and
add project-specific conditioning, batch jobs, and reports. The recorded source
revision is in docs/model-provenance.json. The upstream Apache-2.0 licence text
is retained in licenses/IC-Light-Apache-2.0.txt.

## FaceFusion and HyperSwap

https://github.com/facefusion/facefusion

The scripts call an external, pinned, unmodified FaceFusion checkout. The
recorded checkout identifies its code licence as OpenRAIL-AS and credits
Copyright (c) 2026 Henry Ruhs. HyperSwap and auxiliary detector, landmark,
recognition, and parsing weights have their own terms. The local experiment
notes record ResearchRAIL for HyperSwap and noncommercial restrictions for
some auxiliary weights. Consult the terms attached to the exact components
you obtain; this archive grants no model redistribution or commercial rights.

## LivePortrait

https://github.com/KwaiVGI/LivePortrait

Scripts use the official wrapper, crop utilities, and motion models from a
separate pinned checkout. Code and weight revisions are recorded in
docs/model-provenance.json. That checkout and its weights are not bundled;
retain and follow the upstream notices when obtaining them.

## Other dependencies and project licensing

Python dependencies are recorded in the two pyproject.toml files and uv.lock
files. They retain their respective licences. Source footage, portraits, and
generated media are private local assets and are excluded from publication.

A licence for this project's original code has not yet been selected. Public
availability alone should not be read as a blanket licence for the project,
its adapted portions, its dependencies, or model weights.
