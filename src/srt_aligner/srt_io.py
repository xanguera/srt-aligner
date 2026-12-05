"""Read and write SRT subtitle files.

Only the timings change; cue text, including formatting tags, is kept as is.
"""

import re
from dataclasses import dataclass, replace
from pathlib import Path

_TIME = r"(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})"
_TIMING = re.compile(rf"^\s*{_TIME}\s*-->\s*{_TIME}(.*)$")


@dataclass(frozen=True)
class Cue:
    start_ms: int
    end_ms: int
    text: str
    # Anything after the end time on the timing line (old position hints).
    extra: str = ""


def _ms(h: str, m: str, s: str, frac: str) -> int:
    # "5" after the comma means 500 ms in a loose file, so pad on the right.
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(frac.ljust(3, "0"))


def format_time(ms: int) -> str:
    ms = max(0, ms)
    h, rest = divmod(ms, 3_600_000)
    m, rest = divmod(rest, 60_000)
    s, ms = divmod(rest, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def decode(data: bytes) -> str:
    """UTF-16 (with BOM), UTF-8 (with or without BOM), else Windows-1252, else Latin-1."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    for encoding in ("utf-8", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            pass
    return data.decode("latin-1")


def parse(text: str) -> list[Cue]:
    """Parse SRT text. Blocks without a valid timing line are skipped."""
    text = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    cues = []
    for block in re.split(r"\n[ \t]*\n", text.strip()):
        lines = block.split("\n")
        for i, line in enumerate(lines[:2]):
            match = _TIMING.match(line)
            if match:
                g = match.groups()
                cues.append(
                    Cue(
                        start_ms=_ms(*g[0:4]),
                        end_ms=_ms(*g[4:8]),
                        text="\n".join(lines[i + 1 :]).rstrip(),
                        extra=g[8].rstrip(),
                    )
                )
                break
    return cues


def read(path: Path) -> list[Cue]:
    return parse(decode(path.read_bytes()))


def render(cues: list[Cue]) -> str:
    blocks = []
    for n, cue in enumerate(cues, start=1):
        timing = f"{format_time(cue.start_ms)} --> {format_time(cue.end_ms)}{cue.extra}"
        blocks.append(f"{n}\n{timing}\n{cue.text}\n")
    return "\n".join(blocks)


def write(path: Path, cues: list[Cue]) -> None:
    path.write_text(render(cues), encoding="utf-8")


def retime(cues: list[Cue], scale: float, offset_s: float) -> list[Cue]:
    """Map each time t to scale * t + offset_s.

    A cue that now ends at or before 0:00 is dropped (it would have no length);
    one that only starts before 0:00 starts at 0:00 instead.
    """

    def f(ms: int) -> int:
        return round(scale * ms + offset_s * 1000)

    out = [replace(c, start_ms=max(0, f(c.start_ms)), end_ms=f(c.end_ms)) for c in cues if f(c.end_ms) > 0]
    return sorted(out, key=lambda c: c.start_ms)
