"""Find how to re-time the subtitles so they line up with the speech.

Each audio window gives one shift: the one where "someone is speaking" (from a
voice detector) best lines up with "a subtitle is on screen" (from the SRT).
Matching on timing, not words, works even when the subtitles are a translation.

Subtitles can also run at the wrong speed, when they were made for a release
at another frame rate (25 fps PAL against 23.976 fps film). Only a handful of
such speed ratios exist, so we try each one: stretch the subtitles by it, find
the shift in every window, and keep the ratio where the windows agree best.
"""

from dataclasses import dataclass

import numpy as np

from .srt_io import Cue, retime

STEP = 0.01  # seconds per timeline sample

# Speed ratios from playing one frame rate at another (PAL speed-up, NTSC
# pull-down), both ways.
FRAME_RATE_RATIOS = sorted({r for x in (25 / 23.976, 24 / 23.976, 25 / 24) for r in (x, 1 / x)})

# A window counts only if its best match is this clear. Picked from runs on a
# real film: right matches scored 0.47-0.70 with a margin of 0.15-0.34; wrong
# ones had margins of 0.08 or less, or disagreed with the other windows.
MIN_SCORE = 0.3
MIN_MARGIN = 0.1
# A rival match must be this far from the best one. Closer than that, the score
# is the same match fading out (a cue is 1-3 s long), not a different answer.
RIVAL_AWAY = 3.0
AGREE = 0.5  # seconds: windows whose shifts are this close agree
# Clear windows that disagree with the chosen shift mean a different cut of the
# film (scenes added or removed). Allow at most one per this many that agree.
AGREE_PER_DISAGREE = 4
PLATEAU = 0.01  # scores this close to the best count as the same flat top
PREFER_PLAIN = 0.05  # keep speed 1.0 unless another ratio scores clearly better


@dataclass(frozen=True)
class WindowShift:
    center: float  # window centre, movie seconds
    shift: float  # seconds to add to the subtitles here
    score: float  # correlation at the best shift, -1..1
    margin: float  # best score minus the best score more than RIVAL_AWAY seconds away

    @property
    def clear(self) -> bool:
        return self.score >= MIN_SCORE and self.margin >= MIN_MARGIN


@dataclass(frozen=True)
class Mapping:
    scale: float  # new time = scale * old time + offset
    offset: float
    windows: list[WindowShift]  # every window, at this scale
    agreeing: list[WindowShift]  # the clear windows the offset comes from


class AlignError(RuntimeError):
    """The windows do not give a trustworthy answer. The message is for the user."""


def _timeline(intervals: list[tuple[float, float]], start: float, n: int) -> np.ndarray:
    line = np.zeros(n)
    for a, b in intervals:
        i, j = round((a - start) / STEP), round((b - start) / STEP)
        line[max(i, 0) : max(min(j, n), 0)] = 1.0
    return line


def find_shift(
    speech: list[tuple[float, float]],
    cues: list[Cue],
    start: float,
    length: float,
    search: float,
) -> WindowShift:
    """Best shift in [-search, +search] for one window, by normalised cross-correlation."""
    n = round(length / STEP)
    k = round(search / STEP)
    s = _timeline(speech, start, n)
    subs = [(c.start_ms / 1000, c.end_ms / 1000) for c in cues]
    u = _timeline(subs, start - search, n + 2 * k)

    s0 = s - s.mean()
    s_norm = np.sqrt((s0**2).sum())
    if s_norm == 0:
        return WindowShift(start + length / 2, 0.0, 0.0, 0.0)

    # num[j] = sum_i s0[i] * u[i + j], for j = 0 .. 2k, through the FFT.
    size = 1 << int(np.ceil(np.log2(len(u) + n)))
    num = np.fft.irfft(np.fft.rfft(u, size) * np.conj(np.fft.rfft(s0, size)), size)[: 2 * k + 1]
    # Spread of u inside each placement of the window, from running sums
    # (u is 0/1, so its square is itself).
    csum = np.concatenate(([0.0], np.cumsum(u)))
    p = (csum[n : n + 2 * k + 1] - csum[: 2 * k + 1]) / n
    u_norm = np.sqrt(np.clip(p * (1 - p), 0, None) * n)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(u_norm > 0, num / (s_norm * u_norm), 0.0)

    best = int(np.argmax(r))
    away = round(RIVAL_AWAY / STEP)
    others = np.concatenate((r[: max(best - away, 0)], r[best + away + 1 :]))
    second = float(others.max()) if len(others) else -1.0
    # Subtitles stay up a little after the speech ends, so the best score is a
    # flat stretch: every shift that keeps the speech inside the subtitle. Its
    # low-index edge is where the subtitle starts as the speech starts.
    edge = best
    while edge > 0 and r[edge - 1] >= r[best] - PLATEAU:
        edge -= 1
    # Index j means subtitle time (t - search + j*STEP) lines up with speech
    # time t, so the subtitles must move by search - j*STEP.
    shift = search - edge * STEP
    return WindowShift(start + length / 2, round(shift, 3), float(r[best]), float(r[best] - second))


def agreeing(windows: list[WindowShift]) -> list[WindowShift]:
    """The largest group of clear windows whose shifts lie within AGREE of each other."""
    clear = sorted((w for w in windows if w.clear), key=lambda w: w.shift)
    best: list[WindowShift] = []
    for i, w in enumerate(clear):
        group = [x for x in clear[i:] if x.shift - w.shift <= AGREE]
        if (len(group), sum(x.score for x in group)) > (len(best), sum(x.score for x in best)):
            best = group
    return best


def align(
    speech: list[tuple[float, float]],
    cues: list[Cue],
    windows: list[tuple[float, float]],
    max_shift: float,
    allow_drift: bool = True,
) -> Mapping:
    """Pick the speed ratio and offset that best line the subtitles up with the speech."""
    scales = [1.0] + (FRAME_RATE_RATIOS if allow_drift else [])
    results = []
    for scale in scales:
        stretched = retime(cues, scale, 0.0)
        ws = [
            find_shift(
                [x for x in speech if x[1] > start and x[0] < start + length], stretched, start, length, max_shift
            )
            for start, length in windows
        ]
        group = agreeing(ws)
        disagree = sum(1 for w in ws if w.clear and w not in group)
        if len(group) >= 2 and disagree * AGREE_PER_DISAGREE <= len(group):
            offset = float(np.median([w.shift for w in group]))
            results.append((sum(w.score for w in group), Mapping(scale, offset, ws, group)))

    if not results:
        plain = [find_shift(speech, cues, s, n, max_shift) for s, n in windows]
        detail = ", ".join(f"{w.shift:+.1f}s" + ("" if w.clear else "?") for w in plain)
        raise AlignError(
            "the audio windows do not agree on one way to shift the subtitles "
            f"(per window: {detail}; ? = unclear). The subtitles may be for a different cut "
            "of the film, or the windows have too little speech; try --windows 16."
        )
    best_value, best = max(results, key=lambda r: r[0])
    plain = next((m for v, m in results if m.scale == 1.0 and v >= best_value - PREFER_PLAIN), None)
    return plain or best
