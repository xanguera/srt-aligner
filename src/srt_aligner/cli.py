"""srt-align: re-time an SRT file so it matches a movie's audio."""

import argparse
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import align, media, srt_io, steps

# A language code as players read it in Movie.<code>.srt: pt, por, pt-BR, zh-Hant.
_LANG = re.compile(r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})?$")


def language_tag(subs: Path) -> str | None:
    """The language code in a name like Movie.pt.srt, or None."""
    tag = Path(subs.stem).suffix.lstrip(".")
    return tag if _LANG.match(tag) else None


def output_path(movie: Path, subs: Path, output: Path | None, lang: str | None) -> tuple[Path, Path | None]:
    """Where to write, and where to save what is there first.

    The default is the movie's name plus the language code, Movie.pt.srt, so a
    player that lists every subtitle file labels ours with its language. The
    code comes from --lang, else from the input's name; with neither it is
    Movie.srt. When the output exists (often the input itself), it is first
    saved as Movie.pt.srt.orig, then .orig-2, ...: still on disk, but players
    do not load it as another track, since the name no longer ends in .srt.
    """
    if output is None:
        tag = lang or language_tag(subs)
        output = movie.with_name(movie.stem + (f".{tag}" if tag else "") + ".srt")
    if not output.exists():
        return output, None
    n = 1
    while (backup := output.with_name(output.name + (".orig" if n == 1 else f".orig-{n}"))).exists():
        n += 1
    return output, backup


def windows(first: float, last: float, duration: float, count: int, length: float) -> list[tuple[float, float]]:
    """(start, length) of each audio window, spread from 10% to 90% of the time the
    subtitles cover (first to last cue), so none lands in the credits.

    On a short film the windows shrink to a third of that time and there are
    fewer of them (at least 3), so they do not all hear the same audio.
    Windows that still come out identical are kept once: the same audio twice
    is not two windows agreeing."""
    span = max(last - first, 0.0)
    length = min(length, duration, max(span / 3, 30.0))
    if span > 0 and length > 0:
        count = min(count, max(3, int(span // length)))
    centres = first + np.linspace(0.1, 0.9, count) * (last - first)
    spans = [(float(min(max(c - length / 2, 0.0), duration - length)), length) for c in centres]
    return list(dict.fromkeys(spans))


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="srt-align", description=__doc__)
    p.add_argument("movie", type=Path, help="video or audio file (any format ffmpeg reads)")
    p.add_argument("subs", type=Path, help="SRT file to re-time")
    p.add_argument(
        "-o", "--output", type=Path,
        help="output SRT (default: the movie's name, the language code, .srt: Movie.pt.srt)",
    )  # fmt: skip
    p.add_argument(
        "--lang",
        help="language code for the output name, such as pt (default: the one in the input's name, if any)",
    )
    p.add_argument("--audio-track", type=int, default=0, help="which audio stream to use, from 0 (default 0)")
    p.add_argument(
        "--windows",
        type=int,
        default=8,
        help="windows for the single offset (default 8); steps mode also checks every 5 minutes",
    )
    p.add_argument("--window-seconds", type=float, default=300.0, help="length of those windows (default 300)")
    p.add_argument(
        "--max-shift", type=float, default=120.0,
        help="largest offset to look for, in seconds (default 120)",
    )  # fmt: skip
    p.add_argument("--no-drift", action="store_true", help="only allow a fixed offset, not a frame-rate speed change")
    p.add_argument(
        "--mode", choices=["steps", "single"], default="steps",
        help="steps (default): one offset, or a few when the film has a step; single: always one offset",
    )  # fmt: skip
    p.add_argument("--dry-run", action="store_true", help="print the result, write nothing")
    p.add_argument(
        "--vad-model", type=Path,
        help="Silero voice model file for whisper.cpp (default: downloaded once to ~/.cache/whisper.cpp)",
    )  # fmt: skip
    args = p.parse_args(argv)
    if args.windows < 2:
        p.error("--windows must be at least 2")
    if args.window_seconds <= 0:
        p.error("--window-seconds must be more than 0")
    # Below this there are no rival shifts to compare with, so every window would look clear.
    if args.max_shift <= align.RIVAL_AWAY:
        p.error(f"--max-shift must be more than {align.RIVAL_AWAY:g}")
    if args.audio_track < 0:
        p.error("--audio-track must be 0 or more")
    if args.lang is not None and not _LANG.match(args.lang):
        p.error("--lang must be a language code such as pt, por or pt-BR")
    return args


def run(args: argparse.Namespace) -> int:
    for path in (args.movie, args.subs, args.vad_model):
        if path is not None and not path.is_file():
            print(f"srt-align: no such file: {path}", file=sys.stderr)
            return 2
    out, backup = output_path(args.movie, args.subs, args.output, args.lang)

    cues = srt_io.read(args.subs)
    if not cues:
        print(f"srt-align: no subtitles found in {args.subs}", file=sys.stderr)
        return 2
    duration, n_audio = media.probe(args.movie)
    if args.audio_track >= n_audio:
        print(f"srt-align: {args.movie} has {n_audio} audio stream(s); no track {args.audio_track}", file=sys.stderr)
        return 2
    vad = args.vad_model or media.vad_model()

    # min, not cues[0]: cues in a file are not always in time order.
    first, last = min(c.start_ms for c in cues) / 1000, max(c.end_ms for c in cues) / 1000
    spans = windows(first, last, duration, args.windows, args.window_seconds)
    speech: list[tuple[float, float]] = []
    with tempfile.TemporaryDirectory(prefix="srt-align-") as tmp:
        # Steps mode reads the whole film: its windows cover all of it.
        parts = [(0.0, duration)] if args.mode == "steps" else spans
        for i, (start, length) in enumerate(parts):
            wav = Path(tmp) / f"window{i}.wav"
            media.extract_audio(args.movie, start, length, args.audio_track, wav)
            speech += [(a + start, b + start) for a, b in media.detect_speech(wav, vad)]

    try:
        if args.mode == "steps":
            mapping = steps.align_steps(
                speech, cues, spans, first, last, duration, args.max_shift, allow_drift=not args.no_drift
            )
        else:
            mapping = align.align(speech, cues, spans, args.max_shift, allow_drift=not args.no_drift)
    except align.AlignError as err:
        print(f"srt-align: {err}", file=sys.stderr)
        return 1

    speed = "" if mapping.scale == 1.0 else f", speed x{mapping.scale:.5f} (frame-rate change)"
    if isinstance(mapping, steps.StepMapping):
        explained = {id(w) for seg in mapping.segments for w in seg.windows}
        for w in mapping.windows:
            used = "used" if id(w) in explained else ("disagrees" if w.clear else "unclear")
            print(f"window at {fmt_clock(w.center)}: shift {w.shift:+.2f}s, score {w.score:.2f} ({used})")
        print(f"result: {len(mapping.segments)} stretches{speed}")
        for seg in mapping.segments:
            begin = "start" if seg.begin == float("-inf") else fmt_clock(seg.begin + seg.offset)
            print(f"  from {begin}: offset {seg.offset:+.2f}s ({len(seg.windows)} windows)")
    else:
        for w in mapping.windows:
            used = "used" if w in mapping.agreeing else ("disagrees" if w.clear else "unclear")
            print(
                f"window at {fmt_clock(w.center)}: shift {w.shift:+.2f}s, "
                f"score {w.score:.2f}, margin {w.margin:.2f} ({used})"
            )
        print(
            f"result: offset {mapping.offset:+.2f}s{speed}, "
            f"from {len(mapping.agreeing)} of {len(mapping.windows)} windows"
        )
    if args.dry_run:
        return 0

    if isinstance(mapping, steps.StepMapping):
        new = steps.retime_steps(cues, mapping)
    else:
        new = srt_io.retime(cues, mapping.scale, mapping.offset)
    dropped = len(cues) - len(new)
    if backup is not None:
        shutil.copy2(out, backup)
        print(f"saved the existing {out.name} as {backup.name}")
    srt_io.write(out, new)
    print(f"wrote {out} ({len(new)} cues{f', dropped {dropped} that now end before 0:00' if dropped else ''})")
    return 0


def fmt_clock(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}"


def main(argv: list[str] | None = None) -> int:
    try:
        return run(parse_args(argv))
    except media.ToolError as err:
        print(f"srt-align: {err}", file=sys.stderr)
        return 1
