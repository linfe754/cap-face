import concurrent.futures
import hashlib
import json
import urllib.request
from pathlib import Path

root=Path(__file__).resolve().parents[1]/"models/head_pose"
root.mkdir(parents=True,exist_ok=True)
repo="KlingTeam/LivePortrait"
provenance=json.loads((root.parents[1]/"docs/model-provenance.json").read_text())
revision=provenance["models"]["head_pose"]["revision"]
names=[f"liveportrait/base_models/{name}.pth" for name in [
    "appearance_feature_extractor","motion_extractor","warping_module","spade_generator"]]
names.append("liveportrait/retargeting_models/stitching_retargeting_module.pth")
def download(name):
    path=root/name
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        url=f"https://huggingface.co/{repo}/resolve/{revision}/{name}?download=true"
        with urllib.request.urlopen(url,timeout=90) as response,path.with_suffix(".partial").open("wb") as stream:
            while block:=response.read(1024*1024):
                stream.write(block)
        path.with_suffix(".partial").replace(path)
    with path.open("rb") as stream:
        checksum=hashlib.file_digest(stream,"sha256").hexdigest()
    print(name,path.stat().st_size,flush=True)
    return {"file":name,"bytes":path.stat().st_size,"sha256":checksum}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    inventory=list(pool.map(download,names))
(root/"sources.json").write_text(json.dumps({"repository":repo,"revision":revision,
                                            "weights":inventory},indent=2))
