"""Lightweight instruction LLM (Qwen2.5-1.5B-Instruct, fp16 on T4)."""
import gc

import torch

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"   # ~1.5B parameters
_tok = _model = None


def load_llm():
    global _tok, _model
    if _model is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        cuda = torch.cuda.is_available()
        try:
            _tok = AutoTokenizer.from_pretrained(MODEL_ID)
            _model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID, torch_dtype=torch.float16 if cuda else torch.float32).to("cuda" if cuda else "cpu").eval()
        except Exception as e:
            raise RuntimeError(f"Failed to load the language model: {e}")
    return _tok, _model


@torch.inference_mode()
def chat(messages, max_new_tokens=400):
    tok, model = load_llm()
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    try:
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None, repetition_penalty=1.05)
    except torch.cuda.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
        raise RuntimeError("GPU out of memory while generating. Try again or restart the runtime.")
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
