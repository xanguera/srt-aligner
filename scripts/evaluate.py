"""Compare single-offset and step modes on real films, from cached speech.

The films are listed in a JSON file kept outside the repo, mapping a short key
to the film's subtitle file (relative to MOVIES_DIR):

    {"film-a": "Film A/Film A.pt.srt", "film-b": "Film B/Film B.pt.srt"}

Speech for each film is read from <cache>/<key>.vad (whisper-vad-speech-segments
output for the whole film's audio) and <cache>/<key>.dur (its duration in
seconds), so the many variants never re-read the films. Make them with:

    ffmpeg -i FILM -map 0:a:0 -vn -ac 1 -ar 16000 -c:a pcm_s16le KEY.wav
    whisper-vad-speech-segments -vm MODEL -f KEY.wav -np > KEY.vad
    ffprobe -v error -show_entries format=duration -of csv=p=0 FILM > KEY.dur

It prints: A, both modes on the real subtitles, with how well each result lines
up with the speech; B, copies with steps added on purpose, for the films where
steps mode finds none; C, the second film's subtitles against the first film's
speech, which both modes must refuse.

usage: uv run python scripts/evaluate.py FILMS_JSON CACHE_DIR MOVIES_DIR
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

from srt_aligner import align, cli, media, srt_io, steps
from srt_aligner.srt_io import Cue


def run(mode: str, speech: list, cues: list[Cue], duration: float) -> tuple[list[Cue] | None, str]:
    """Aligned cues and a one-line description, or None and the refusal."""
    first, last = min(c.start_ms for c in cues) / 1000, max(c.end_ms for c in cues) / 1000
    spans = cli.windows(first, last, duration, 8, 300)
    try:
        if mode == "single":
            m = align.align(speech, cues, spans, 120)
        else:
            m = steps.align_steps(speech, cues, spans, first, last, duration, 120)
    except align.AlignError:
        return None, "refused"
    speed = "" if m.scale == 1.0 else f" x{m.scale:.5f}"
    if isinstance(m, steps.StepMapping):
        segs = ", ".join(
            ("start" if s.begin == float("-inf") else cli.fmt_clock(s.begin + s.offset)) + f" {s.offset:+.2f}"
            for s in m.segments
        )
        return steps.retime_steps(cues, m), f"steps{speed}: {segs}"
    return srt_io.retime(cues, m.scale, m.offset), f"offset{speed} {m.offset:+.2f}"


def dense_check(speech: list, out: list[Cue], duration: float) -> tuple[float, float, int]:
    """Remaining shift after alignment, in 120 s windows every 120 s: median and
    90th percentile of its size over windows with a clear match, and their count."""
    first, last = min(c.start_ms for c in out) / 1000, max(c.end_ms for c in out) / 1000
    res = []
    for start in np.arange(max(first, 0), min(last, duration) - 120, 120):
        sp = [x for x in speech if x[1] > start and x[0] < start + 120]
        w = align.find_shift(sp, out, float(start), 120, 5)
        if w.score >= align.MIN_SCORE:
            res.append(abs(w.shift))
    if not res:
        return float("nan"), float("nan"), 0
    return statistics.median(res), float(np.percentile(res, 90)), len(res)


def stepped(cues: list[Cue], scale: float, changes: list[tuple[float, float]]) -> list[Cue]:
    """Stretch by scale, then add each (from time, extra seconds) step on top."""
    out = []
    for c in cues:
        s, e = c.start_ms * scale, c.end_ms * scale
        extra = sum(d for t, d in changes if s >= t * 1000) * 1000
        out.append(Cue(round(s + extra), round(e + extra), c.text, c.extra))
    return out


def errors(out: list[Cue] | None, truth: list[Cue]) -> str:
    if out is None:
        return "refused"
    if len(out) != len(truth):
        return f"cue count {len(out)} != {len(truth)}"
    e = [abs(a.start_ms - b.start_ms) / 1000 for a, b in zip(out, truth, strict=True)]
    big = sum(x > 0.5 for x in e) / len(e)
    return f"median {statistics.median(e):.3f}s  p95 {np.percentile(e, 95):.3f}s  >0.5s {big:6.1%}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("films", type=Path, help="JSON file: film key -> subtitle file relative to MOVIES_DIR")
    p.add_argument("cache", type=Path, help="folder with <key>.vad and <key>.dur per film")
    p.add_argument("movies", type=Path, help="folder that holds the film folders")
    args = p.parse_args()
    films: dict[str, str] = json.loads(args.films.read_text(encoding="utf-8"))
    if len(films) < 2:
        p.error("list at least 2 films (part C needs a second film)")

    speech, dur, cues = {}, {}, {}
    for key, rel in films.items():
        speech[key] = media.parse_vad_output((args.cache / f"{key}.vad").read_text(encoding="utf-8"))
        dur[key] = float((args.cache / f"{key}.dur").read_text(encoding="utf-8"))
        cues[key] = srt_io.read(args.movies / rel)

    print("A. Real subtitles: result, then the dense check (median / p90 of the remaining shift)")
    single_out = {}
    step_free = []
    identical = True
    for key in films:
        out1, d1 = run("single", speech[key], cues[key], dur[key])
        out2, d2 = run("steps", speech[key], cues[key], dur[key])
        single_out[key] = out1
        for name, out, d in (("single", out1, d1), ("steps ", out2, d2)):
            chk = dense_check(speech[key], out, dur[key]) if out else None
            q = f"{chk[0]:.3f} / {chk[1]:.3f} over {chk[2]} windows" if chk else "-"
            print(f"  {key:9s} {name} {d:60s} {q}")
        if out1 is not None and out2 is not None and not d2.startswith("steps"):
            step_free.append(key)
            identical &= srt_io.render(out1) == srt_io.render(out2)
    print(f"  step-free films: {', '.join(step_free)}; steps output identical to single: {identical}")

    print("\nB. Steps added on purpose (error per line against the film's own single-offset result)")
    for key in step_free:
        base, truth = cues[key], single_out[key]
        bq = dense_check(speech[key], truth, dur[key])
        base_q = f"{bq[0]:.2f}/{bq[1]:.2f}"
        first, last = min(c.start_ms for c in base) / 1000, max(c.end_ms for c in base) / 1000

        def at(f: float, first: float = first, last: float = last) -> float:
            return first + f * (last - first)

        variants = {
            "1 +0.5s at 40%": stepped(base, 1.0, [(at(0.4), 0.5)]),
            "2 -2s at 60%": stepped(base, 1.0, [(at(0.6), -2.0)]),
            "3 +30s at 50% (cut)": stepped(base, 1.0, [(at(0.5), 30.0)]),
            "4 +1s at 30%, -0.7s at 70%": stepped(base, 1.0, [(at(0.3), 1.0), (at(0.7), -0.7)]),
            "5 25fps, +1s at 50%": stepped(base, 23.976 / 25, [(at(0.5) * 23.976 / 25, 1.0)]),
            "6 control": base,
        }
        for name, v in variants.items():
            out1, d1 = run("single", speech[key], v, dur[key])
            out2, d2 = run("steps", speech[key], v, dur[key])
            same = ""
            if name.startswith("6"):
                same = "  identical" if out1 and out2 and srt_io.render(out1) == srt_io.render(out2) else "  DIFFERENT"
            print(f"  {key:9s} {name:27s} single: {errors(out1, truth):42s} steps: {errors(out2, truth)}{same}")
            q = []
            for out in (out1, out2):
                chk = dense_check(speech[key], out, dur[key]) if out else None
                q.append(f"{chk[0]:.2f}/{chk[1]:.2f}" if chk else "-")
            print(f"  {'':9s} {'':27s} {d2:55s} speech check single {q[0]}  steps {q[1]}  (unmodified: {base_q})")

    one, two = list(films)[:2]
    print(f"\nC. Another film's subtitles ({two} on {one})")
    for mode in ("single", "steps"):
        _, d = run(mode, speech[one], cues[two], dur[one])
        print(f"  {mode}: {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
