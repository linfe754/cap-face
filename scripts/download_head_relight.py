import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path

root=Path(__file__).resolve().parents[1]
models=root/"models/head_relight"
models.mkdir(parents=True,exist_ok=True)
provenance=json.loads((root/"docs/model-provenance.json").read_text())["models"]["head_relight"]
base="stablediffusionapi/realistic-vision-v51"
ic="lllyasviel/ic-light"
base_sha=provenance["base"]["revision"]
ic_sha=provenance["relighter"]["revision"]
files=[
    (base,base_sha,p,models/"realistic-vision-v51"/p)
    for p in ["unet/config.json","unet/diffusion_pytorch_model.safetensors",
              "vae/config.json","vae/diffusion_pytorch_model.safetensors",
              "text_encoder/config.json","text_encoder/model.safetensors",
              "tokenizer/merges.txt","tokenizer/special_tokens_map.json",
              "tokenizer/tokenizer_config.json","tokenizer/vocab.json"]
]
files.append((ic,ic_sha,"iclight_sd15_fc.safetensors",models/"iclight_sd15_fc.safetensors"))
def download(item):
    repo,revision,name,dest=item
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        print("Cached",name,flush=True)
        return
    url=f"https://huggingface.co/{repo}/resolve/{revision}/{name}?download=true"
    temporary=dest.with_suffix(dest.suffix+".partial")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=90) as response, temporary.open("wb") as stream:
                while block:=response.read(1024*1024):
                    stream.write(block)
            temporary.replace(dest)
            print("Downloaded",name,dest.stat().st_size,flush=True)
            return
        except Exception as error:
            print("Retry",name,str(error),flush=True)
            if attempt==2:
                raise
            time.sleep(2)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
    list(executor.map(download,files))
(models/"sources.json").write_text(json.dumps({
    "base":{"repository":base,"revision":base_sha},
    "relighter":{"repository":ic,"revision":ic_sha},
    "files":[str(item[3].relative_to(models)) for item in files],
},indent=2))
print("Model downloads complete.",flush=True)
