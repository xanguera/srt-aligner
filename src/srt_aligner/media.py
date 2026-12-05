"""Talk to the outside tools (ffprobe, ffmpeg, whisper-vad-speech-segments) and fetch the voice model."""

import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path


class ToolError(RuntimeError):
    """A tool is missing or failed. The message is meant for the user."""


def _run(cmd: list[str]) -> str:
    if shutil.which(cmd[0]) is None:
        raise ToolError(f"{cmd[0]} not found. Install ffmpeg and whisper.cpp (macOS: brew install ffmpeg whisper-cpp)")
    proc = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
        raise ToolError(f"{cmd[0]} failed: " + " | ".join(detail))
    return proc.stdout


def probe(path: Path) -> tuple[float, int]:
    """Return the media duration in seconds and how many audio streams it has."""
    out = _run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "json", str(path)]
    )
    info = json.loads(out)
    try:
        duration = float(info["format"]["duration"])
    except (KeyError, ValueError) as err:
        raise ToolError(f"ffprobe could not read the duration of {path}") from err
    audio = sum(1 for s in info.get("streams", []) if s.get("codec_type") == "audio")
    return duration, audio


def extract_audio(movie: Path, start: float, length: float, audio_track: int, out: Path) -> None:
    """Cut one window of audio as 16 kHz mono WAV, the format whisper-cli needs."""
    # No seek at all for a window at 0:00. On an AVI whose MP3 audio starts with
    # a damaged frame (The Terminal), "-ss 0" made the audio come out 2.1 s
    # early; seeks to later points were exact.
    seek = ["-ss", f"{start:.3f}"] if start > 0 else []
    _run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            *seek, "-t", f"{length:.3f}", "-i", str(movie),
            "-map", f"0:a:{audio_track}", "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(out),
        ]
    )  # fmt: skip
    # ffmpeg can exit 0 and still write a short or empty file; check it.
    got, _ = probe(out)
    if got < 0.9 * length:
        raise ToolError(f"audio window at {start:.0f}s came out {got:.1f}s long, expected {length:.1f}s")


# Silero voice activity model for whisper.cpp, pinned to one revision and checked
# by hash, so a file changed upstream can never be used silently.
VAD_URL = (
    "https://huggingface.co/ggml-org/whisper-vad/resolve/"
    "9ffd54a1e1ee413ddf265af9913beaf518d1639b/ggml-silero-v6.2.0.bin"
)
VAD_SHA256 = "2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987"
MODEL_DIR = Path.home() / ".cache" / "whisper.cpp"


def vad_model(url: str = VAD_URL, sha256: str = VAD_SHA256, folder: Path = MODEL_DIR) -> Path:
    """Path of the voice model, downloaded once (885 KB) and checked by its SHA-256.

    The download goes to a temporary file in the same folder and is renamed only
    when complete and verified, so a stopped or corrupt download is never used.
    """
    path = folder / url.rsplit("/", 1)[-1]
    if path.is_file() and _sha256(path) == sha256:
        return path
    folder.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=folder, prefix=path.name + ".", suffix=".part")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as resp:
            shutil.copyfileobj(resp, out)
        got = _sha256(tmp)
        if got != sha256:
            raise ToolError(f"the voice model download failed its check (sha256 {got}); try again")
        tmp.replace(path)
    except (OSError, http.client.HTTPException) as err:
        raise ToolError(f"could not download the voice model from {url}: {err}") from err
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def detect_speech(wav: Path, vad_model: Path) -> list[tuple[float, float]]:
    """Return (start, end) seconds of each stretch of speech in the file.

    Uses whisper.cpp's voice activity detector (Silero). Whisper's own
    transcript timestamps are too coarse for this: they can be 10 s off.
    """
    out = _run(["whisper-vad-speech-segments", "-vm", str(vad_model), "-f", str(wav), "-np"])
    return parse_vad_output(out)


_SEGMENT = re.compile(r"start = ([\d.]+), end = ([\d.]+)")


def parse_vad_output(text: str) -> list[tuple[float, float]]:
    """Speech stretches from whisper-vad-speech-segments, which prints hundredths of a second."""
    return [(float(a) / 100, float(b) / 100) for a, b in _SEGMENT.findall(text) if float(b) > float(a)]
