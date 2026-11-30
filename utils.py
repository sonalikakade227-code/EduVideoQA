"""Small helpers: time formatting and timestamp parsing."""
import re


def fmt_time(seconds: float) -> str:
    s = int(max(0, round(seconds)))
    h, r = divmod(s, 3600)
    m, sec = divmod(r, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def fmt_range(a: float, b: float) -> str:
    return f"{fmt_time(a)}–{fmt_time(b)}"


_CLOCK = re.compile(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b")
_MINUTE_N = re.compile(r"\bminute\s+(\d{1,3})\b", re.I)
_N_MIN = re.compile(r"\b(\d{1,3})\s*(?:min|mins|minute|minutes)\b", re.I)


def parse_timestamp(text: str):
    """Return seconds if the text mentions a time such as 15:30, 1:02:10,
    'minute 12' or '12 minutes'. Otherwise None."""
    m = _CLOCK.search(text)
    if m:
        a, b, c = m.groups()
        return int(a) * 3600 + int(b) * 60 + int(c) if c else int(a) * 60 + int(b)
    m = _MINUTE_N.search(text) or _N_MIN.search(text)
    if m:
        return int(m.group(1)) * 60
    return None


def word_count(text: str) -> int:
    return len(text.split())
