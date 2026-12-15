import hashlib
import json
import urllib.request
from pathlib import Path

root=Path(__file__).resolve().parents[1]/"models/head_relight"
sources=json.loads((root/"sources.json").read_text())
for tag in ["base","relighter"]:
    info=sources[tag]
    url=f'https://huggingface.co/{info["repository"]}/resolve/{info["revision"]}/README.md'
    try:
        data=urllib.request.urlopen(url,timeout=30).read()
        (root/f"{tag}_model_card.md").write_bytes(data)
    except OSError as error:
        print("Model-card download:",tag,error)
inventory=[]
for path in root.rglob("*.safetensors"):
    with path.open("rb") as stream:
        checksum=hashlib.file_digest(stream,"sha256").hexdigest()
    inventory.append({"file":str(path.relative_to(root)),"bytes":path.stat().st_size,
                      "sha256":checksum})
(root/"checksums.json").write_text(json.dumps(inventory,indent=2))
print("Recorded",len(inventory),"model checksums.")
