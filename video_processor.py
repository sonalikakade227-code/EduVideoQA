"""FFmpeg-based video handling. Never decodes the whole video into memory."""
import json
import os
import shutil
import subprocess

SUPPORTED = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}


class VideoError(Exception):
    """User-facing video problem."""


def check_ffmpeg():
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        raise VideoError("FFmpeg/ffprobe not found. On Colab/Ubuntu run: apt-get install -y ffmpeg")


def validate(path):
    if not path or not os.path.exists(path):
        raise VideoError("No video file found. Please upload a lecture video first.")
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED:
        raise VideoError(f"Unsupported file type '{ext}'. Use one of: {', '.join(sorted(SUPPORTED))}")


def _run(cmd, timeout=None):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def get_duration(path):
    """Duration in seconds, or None if metadata is missing/invalid (never assumed)."""
    try:
        r = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path], 60)
        d = float(json.loads(r.stdout or "{}").get("format", {}).get("duration"))
        return d if d > 0 else None
    except Exception:
        return None


def has_audio(path):
    try:
        r = _run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                  "stream=index", "-of", "csv=p=0", path], 60)
        return bool(r.stdout.strip())
    except Exception:
        return True  # let the extraction step decide


def extract_audio(video, out_wav):
    """16 kHz mono WAV, streamed by ffmpeg (constant memory)."""
    r = _run(["ffmpeg", "-y", "-i", video, "-vn", "-ac", "1", "-ar", "16000",
              "-c:a", "pcm_s16le", out_wav])
    if r.returncode != 0 or not os.path.exists(out_wav) or os.path.getsize(out_wav) < 1000:
        raise VideoError("Audio extraction failed. The file may be corrupt or have no audio track.\n"
                         + (r.stderr or "")[-300:])
    return out_wav


def extract_frame(video, t, out_jpg):
    """Grab ONE frame at time t (fast seek). Returns path or None."""
    r = _run(["ffmpeg", "-y", "-ss", f"{max(0, t):.2f}", "-i", video, "-frames:v", "1",
              "-vf", "scale=768:-2", "-q:v", "3", out_jpg], 120)
    return out_jpg if r.returncode == 0 and os.path.exists(out_jpg) else None
