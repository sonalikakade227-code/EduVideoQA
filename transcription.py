"""Whisper speech-to-text via the Hugging Face ASR pipeline (timestamps kept)."""
import gc

import torch

WHISPER_GPU = "openai/whisper-small"   # ~244M params
WHISPER_CPU = "openai/whisper-base"    # fallback when no GPU
LANGUAGE = "english"                   # set to None for auto-detect (multilingual lectures)


def transcribe(wav_path, duration=None):
    """Returns [{'text','start','end'}, ...]. Model is freed afterwards to save VRAM."""
    from transformers import pipeline
    cuda = torch.cuda.is_available()
    try:
        pipe = pipeline("automatic-speech-recognition",
                        model=WHISPER_GPU if cuda else WHISPER_CPU,
                        torch_dtype=torch.float16 if cuda else torch.float32,
                        device=0 if cuda else -1)
    except Exception as e:
        raise RuntimeError(f"Failed to load Whisper: {e}")
    try:
        gen = {"task": "transcribe"}
        if LANGUAGE:
            gen["language"] = LANGUAGE
        out = pipe(wav_path, chunk_length_s=30, batch_size=8 if cuda else 1,
                   return_timestamps=True, generate_kwargs=gen)
    except torch.cuda.OutOfMemoryError:
        raise RuntimeError("GPU ran out of memory during transcription. Restart the runtime and retry.")
    except Exception as e:
        raise RuntimeError(f"Whisper transcription failed: {e}")
    finally:
        del pipe
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()

    raw = out.get("chunks") or []
    segs, prev_text = [], None
    for i, ch in enumerate(raw):
        text = (ch.get("text") or "").strip()
        s, e = ch.get("timestamp") or (None, None)
        if not text or text == prev_text:      # skip empties and immediate repeats (Whisper loops)
            continue
        prev_text = text
        if s is None:
            s = segs[-1]["end"] if segs else 0.0
        if e is None:                          # last segment often has no end time
            nxt = next((c["timestamp"][0] for c in raw[i + 1:] if c["timestamp"][0] is not None), None)
            e = nxt if nxt is not None else (duration if duration else s + 5.0)
        segs.append({"text": text, "start": float(s), "end": float(max(e, s))})
    return segs
