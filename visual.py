"""EXPERIMENTAL stage 2: describe selected frames on demand with a small VLM.
Frames are NOT indexed; only frames near the retrieved timestamps are described."""
import os

import torch
from PIL import Image

from video_processor import extract_frame

MODEL_ID = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
_proc = _model = None


def _load():
    global _proc, _model
    if _model is None:
        from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
        _proc = AutoProcessor.from_pretrained(MODEL_ID)
        _model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        ).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return _proc, _model


@torch.inference_mode()
def describe_frame_at(video, t, out_dir, prompt):
    os.makedirs(out_dir, exist_ok=True)
    path = extract_frame(video, t, os.path.join(out_dir, f"frame_{int(t)}.jpg"))
    if not path:
        return None
    proc, model = _load()
    img = Image.open(path).convert("RGB")
    conv = [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image"}]}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True)
    inputs = proc(images=img, text=text, return_tensors="pt").to(model.device, model.dtype)
    out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    return proc.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
