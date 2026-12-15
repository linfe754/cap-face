"""Headless IC-Light local relighting, adapted from the upstream official demo."""
# Adapted from IC-Light; see THIRD_PARTY_NOTICES.md and licenses/IC-Light-Apache-2.0.txt.
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.environ["HF_HOME"]=str(ROOT/"work/hf_head_cache")
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"

import numpy as np
import safetensors.torch as sf
import torch
from diffusers import (
    AutoencoderKL,
    DPMSolverMultistepScheduler,
    StableDiffusionImg2ImgPipeline,
    UNet2DConditionModel,
)
from diffusers.models.attention_processor import AttnProcessor2_0
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(4)
    models=ROOT/"models/head_relight"
    base=models/"realistic-vision-v51"
    work=ROOT/"work"/os.environ.get("HEAD_RELIGHT_WORK","head_relight")
    print("Loading local weights on",torch.cuda.get_device_name(0),flush=True)
    tokenizer=CLIPTokenizer.from_pretrained(base,subfolder="tokenizer",local_files_only=True)
    text=CLIPTextModel.from_pretrained(base,subfolder="text_encoder",
                                      torch_dtype=torch.float16,local_files_only=True)
    vae=AutoencoderKL.from_pretrained(base,subfolder="vae",torch_dtype=torch.bfloat16,
                                      local_files_only=True)
    unet=UNet2DConditionModel.from_pretrained(base,subfolder="unet",
                                             torch_dtype=torch.float16,local_files_only=True)
    original=unet.conv_in
    replacement=torch.nn.Conv2d(8,original.out_channels,original.kernel_size,
                                original.stride,original.padding,dtype=torch.float16)
    replacement.weight.zero_()
    replacement.weight[:,:4].copy_(original.weight)
    replacement.bias.copy_(original.bias)
    unet.conv_in=replacement
    offsets=sf.load_file(str(models/"iclight_sd15_fc.safetensors"))
    state=unet.state_dict()
    if set(state)!=set(offsets):
        raise RuntimeError("IC-Light/base weight key mismatch")
    for key,value in state.items():
        value.add_(offsets[key].to(value.dtype))
    del offsets,state
    unet_original_forward=unet.forward

    def forward(sample,timestep,encoder_hidden_states,**kwargs):
        concat=kwargs["cross_attention_kwargs"]["concat_conds"].to(sample)
        concat=torch.cat([concat]*(sample.shape[0]//concat.shape[0]),dim=0)
        sample=torch.cat([sample,concat],dim=1)
        kwargs["cross_attention_kwargs"]={}
        return unet_original_forward(sample,timestep,encoder_hidden_states,**kwargs)
    unet.forward=forward
    unet.set_attn_processor(AttnProcessor2_0())
    vae.set_attn_processor(AttnProcessor2_0())
    unet.to("cuda")
    vae.to("cuda")
    text.to("cuda")
    scheduler=DPMSolverMultistepScheduler(
        num_train_timesteps=1000,beta_start=0.00085,beta_end=0.012,
        beta_schedule="scaled_linear",algorithm_type="sde-dpmsolver++",
        use_karras_sigmas=True,steps_offset=1,
    )
    # Upstream IC-Light pipeline construction, entirely offline.
    pipeline=StableDiffusionImg2ImgPipeline(
        vae=vae,text_encoder=text,tokenizer=tokenizer,unet=unet,scheduler=scheduler,
        safety_checker=None,requires_safety_checker=False,feature_extractor=None,
        image_encoder=None,
    )

    def latent(name):
        array=np.array(Image.open(work/f"{name}.png").convert("RGB")).astype(np.float32)
        tensor=torch.from_numpy(array/127.5-1).permute(2,0,1)[None]
        tensor=tensor.to("cuda",dtype=torch.bfloat16)
        return (vae.encode(tensor).latent_dist.mode()*vae.config.scaling_factor).half()

    condition=latent("conditioning")
    initial=latent("initial")
    variants=[
        ("restrained",0.38,112358,
         ("cinematic film still, same man with short dark hair, serious focused expression, "
         "dark navy armor, cloudy battlefield at dusk, subtle orange firelight from left, "
         "cool blue skylight from right, low key lighting, realistic shadows, skin texture")),
        ("dramatic",0.55,112359,
         ("cinematic film still, same man with short dark hair, serious focused expression, "
         "dark navy armor, smoky battlefield at dusk, warm orange fire lighting left cheek, "
         "cold blue rim light from upper right, deep directional shadows, realistic skin")),
    ]
    negative="helmet, hat, glasses, beard, smiling, deformed, plastic skin, overexposed"
    report=[]
    for name,strength,seed,prompt in variants:
        print("Rendering",name,flush=True)
        result=pipeline(
            prompt=prompt,negative_prompt=negative,image=initial,strength=strength,
            num_inference_steps=64,guidance_scale=2.0,
            generator=torch.Generator("cuda").manual_seed(seed),
            cross_attention_kwargs={"concat_conds":condition},output_type="latent",
        ).images
        pixels=vae.decode(result.to(torch.bfloat16)/vae.config.scaling_factor).sample
        pixels=(pixels[0].float().permute(1,2,0).cpu().numpy()*127.5+127.5).clip(0,255)
        if not np.isfinite(pixels).all():
            raise RuntimeError("Nonfinite generated image")
        Image.fromarray(pixels.astype(np.uint8)).save(work/f"relit_{name}.png")
        report.append({"variant":name,"strength":strength,"seed":seed,"prompt":prompt})
        print("Saved",name,"peak VRAM GiB",torch.cuda.max_memory_allocated()/2**30,flush=True)
    (work/"relighting_runs.json").write_text(json.dumps({
        "tool":"IC-Light local","code_revision":"bcf3f29ca85be8a4686215f477b546f5030be8b7",
        "gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,
        "negative_prompt":negative,"variants":report,
    },indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
