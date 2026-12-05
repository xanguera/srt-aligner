"""More than one offset per film, only when the film needs it.

Subtitles made for a slightly different release can be off by one amount up to
some point and by another after it (a logo added, a longer intermission, a few
frames lost at a reel change, a cut). We measure the shift in many consecutive
windows and fit a staircase: flat stretches with a step between them. A step
is accepted only when both sides are long and consistent, so ordinary noise
never creates one. Each step is then placed in a gap between two subtitle
lines, where the lines on both sides fit the speech best.

When no step is found, the result is exactly the single-offset one.
"""

from dataclasses import dataclass, replace

import numpy as np

from . import align
from .align import AlignError, WindowShift, find_shift
from .srt_io import Cue

WINDOW = 300.0  # seconds per window
MIN_SEGMENT = 3  # clear windows a flat stretch needs (15 minutes of film)
MIN_STEP = 0.25  # seconds: smaller differences between stretches are noise
MAX_STEPS = 4
# A step must make the fit better by this many times the film's own noise (how
# much neighbouring windows differ). Measured on the five test films: one step
# improved step-free films by under 1x their noise, and real steps of 0.3-0.5 s
# by 7x to 90x. The floor keeps a very clean film from splitting over nothing.
STEP_NOISES = 4.0
MIN_PENALTY = 0.3  # seconds
OUTLIER_CAP = 1.0  # one wild window costs at most this much in the fit


@dataclass(frozen=True)
class Segment:
    begin: float  # stretched subtitle time where this offset starts (-inf for the first)
    offset: float
    windows: list[WindowShift]


@dataclass(frozen=True)
class StepMapping:
    scale: float
    segments: list[Segment]
    windows: list[WindowShift]  # every window, at this scale
    outliers: list[WindowShift]  # clear windows no segment explains


def dense_windows(first: float, last: float, duration: float) -> list[tuple[float, float]]:
    """Consecutive, non-overlapping windows over the subtitled span."""
    span = max(last - first, 0.0)
    length = min(WINDOW, duration, max(span / 3, 30.0))
    count = max(3, int(span // length)) if length > 0 else 1
    starts = first + (np.arange(count) + 0.5) * (span / count) - length / 2
    spans = [(float(min(max(s, 0.0), duration - length)), length) for s in starts]
    return list(dict.fromkeys(spans))


def _fit_cost(x: np.ndarray) -> tuple[float, float]:
    """Misfit and level of one stretch. A stretch needs MIN_SEGMENT windows that
    agree with its level; two wild windows and a normal one are not a stretch."""
    level = float(np.median(x))
    if int((np.abs(x - level) <= align.AGREE).sum()) < MIN_SEGMENT:
        return float("inf"), level
    return float(np.minimum(np.abs(x - level), OUTLIER_CAP).sum()), level


def noise(x: np.ndarray) -> float:
    """How much the shift wobbles from one window to the next, as a standard deviation.

    Taken from differences of neighbours, so a step (one big difference) barely
    moves it; the median keeps outliers out.
    """
    return float(1.4826 * np.median(np.abs(np.diff(x))) / np.sqrt(2)) if len(x) > 1 else 0.0


def staircase(shifts: list[float]) -> list[tuple[int, int, float]]:
    """Best piecewise-constant fit, as (first index, end index, level) per stretch.

    Exact dynamic programming over where the steps go. Each stretch has at least
    MIN_SEGMENT points; at most MAX_STEPS steps; each step costs STEP_NOISES
    times the film's noise (at least MIN_PENALTY). Neighbouring stretches closer
    than MIN_STEP are merged afterwards.
    """
    x = np.asarray(shifts, dtype=float)
    n = len(x)
    if n < 2 * MIN_SEGMENT:
        return [(0, n, float(np.median(x)))] if n else []
    penalty = max(STEP_NOISES * noise(x), MIN_PENALTY)
    inf = float("inf")
    cost = {(i, j): _fit_cost(x[i:j]) for i in range(n) for j in range(i + MIN_SEGMENT, n + 1)}
    # best[k][j]: lowest cost of the first j points split into k + 1 stretches.
    best = [[inf] * (n + 1) for _ in range(MAX_STEPS + 1)]
    back: list[list[int]] = [[-1] * (n + 1) for _ in range(MAX_STEPS + 1)]
    for j in range(MIN_SEGMENT, n + 1):
        best[0][j] = cost[0, j][0]
    for k in range(1, MAX_STEPS + 1):
        for j in range(MIN_SEGMENT * (k + 1), n + 1):
            for i in range(MIN_SEGMENT * k, j - MIN_SEGMENT + 1):
                c = best[k - 1][i] + cost[i, j][0] + penalty
                if c < best[k][j]:
                    best[k][j], back[k][j] = c, i
    k = min(range(MAX_STEPS + 1), key=lambda k: (best[k][n], k))
    if best[k][n] == float("inf"):
        return [(0, n, float(np.median(x)))]
    cuts, j = [], n
    while k > 0:
        i = back[k][j]
        cuts.append(i)
        j, k = i, k - 1
    bounds = [0, *reversed(cuts), n]
    pieces = [(a, b, cost[a, b][1]) for a, b in zip(bounds, bounds[1:], strict=False)]
    merged = [pieces[0]]
    for a, b, level in pieces[1:]:
        pa, _, plevel = merged[-1]
        if abs(level - plevel) < MIN_STEP:
            merged[-1] = (pa, b, float(np.median(x[pa:b])))
        else:
            merged.append((a, b, level))
    return merged


class _Coverage:
    """Seconds of speech before any time, for fast overlap sums."""

    def __init__(self, speech: list[tuple[float, float]]) -> None:
        merged: list[list[float]] = []
        for a, b in sorted(speech):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        self.starts = np.array([m[0] for m in merged])
        self.ends = np.array([m[1] for m in merged])
        self.before = np.concatenate(([0.0], np.cumsum(self.ends - self.starts)))

    def upto(self, t: float) -> float:
        i = int(np.searchsorted(self.starts, t, side="right"))
        if i == 0:
            return 0.0
        return float(self.before[i - 1] + min(t, self.ends[i - 1]) - self.starts[i - 1])

    def overlap(self, a: float, b: float) -> float:
        return self.upto(b) - self.upto(a) if b > a else 0.0


def place_step(cues: list[Cue], coverage: _Coverage, before: float, after: float, lo: float, hi: float) -> float:
    """Where the step from offset `before` to `after` goes, as stretched subtitle time.

    Candidates are the gaps between lines whose (stretched) times fall between
    lo and hi. The lines before a candidate move by `before`, the ones after by
    `after`; the candidate whose lines overlap the most speech wins.
    """
    times = [(c.start_ms / 1000, c.end_ms / 1000) for c in cues]
    idx = [i for i, (s, _) in enumerate(times) if lo <= s <= hi]
    if not idx:
        return (lo + hi) / 2
    first, last = idx[0], idx[-1]
    with_before = np.array(
        [coverage.overlap(times[i][0] + before, times[i][1] + before) for i in range(first, last + 1)]
    )
    with_after = np.array([coverage.overlap(times[i][0] + after, times[i][1] + after) for i in range(first, last + 1)])
    # Candidate m: lines first..first+m-1 use `before`, the rest use `after`.
    score = np.concatenate(([0.0], np.cumsum(with_before))) + np.concatenate((np.cumsum(with_after[::-1])[::-1], [0.0]))
    q = first + int(np.argmax(score))  # the first line that takes `after`
    if q == len(times):
        return times[-1][1]
    # Halfway through the gap, but never after line q starts: when the line
    # before it overlaps it, halfway would give line q the old offset.
    prev_end = times[q - 1][1] if q > 0 else times[q][0]
    return min((prev_end + times[q][0]) / 2, times[q][0])


def _fit_scale(
    speech: list[tuple[float, float]], cues: list[Cue], spans: list[tuple[float, float]], max_shift: float, scale: float
) -> tuple[float, list[WindowShift], list[tuple[int, int, float]], list[WindowShift], list[WindowShift]] | None:
    stretched = align.retime(cues, scale, 0.0)
    ws = [find_shift([x for x in speech if x[1] > s and x[0] < s + n], stretched, s, n, max_shift) for s, n in spans]
    clear = [w for w in ws if w.clear]
    if len(clear) < 2:
        return None
    pieces = staircase([w.shift for w in clear])
    explained = [w for a, b, level in pieces for w in clear[a:b] if abs(w.shift - level) <= align.AGREE]
    outliers = [w for w in clear if w not in explained]
    if len(explained) < 2 or len(outliers) * align.AGREE_PER_DISAGREE > len(explained):
        return None
    return sum(w.score for w in explained), ws, pieces, clear, outliers


def align_steps(
    speech: list[tuple[float, float]],
    cues: list[Cue],
    single_spans: list[tuple[float, float]],
    first: float,
    last: float,
    duration: float,
    max_shift: float,
    allow_drift: bool = True,
) -> align.Mapping | StepMapping:
    """A single-offset Mapping when the film has no step, else a StepMapping."""
    spans = dense_windows(first, last, duration)
    scales = [1.0] + (align.FRAME_RATE_RATIOS if allow_drift else [])
    fits = [(s, f) for s in scales if (f := _fit_scale(speech, cues, spans, max_shift, s)) is not None]
    if not fits:
        # Nothing to build a staircase on: the single-offset answer, or its refusal.
        return align.align(speech, cues, single_spans, max_shift, allow_drift)
    best_value = max(f[0] for _, f in fits)
    scale, (_, ws, pieces, clear, outliers) = next(
        ((s, f) for s, f in fits if s == 1.0 and f[0] >= best_value - align.PREFER_PLAIN),
        max(fits, key=lambda sf: sf[1][0]),
    )
    if len(pieces) == 1:
        try:
            return align.align(speech, cues, single_spans, max_shift, allow_drift)
        except AlignError:
            # The single-offset windows were too few or too spread to agree, but
            # the many windows here do: one stretch, at its median.
            # Offset from the windows that agree, as single mode takes it.
            agree = [w for w in clear if abs(w.shift - pieces[0][2]) <= align.AGREE]
            return align.Mapping(scale, float(np.median([w.shift for w in agree])), ws, agree)

    coverage = _Coverage(speech)
    stretched = align.retime(cues, scale, 0.0)
    segments = []
    for k, (a, b, level) in enumerate(pieces):
        if k == 0:
            begin = float("-inf")
        else:
            prev = pieces[k - 1]
            # Between the centre of the last window of the previous stretch and
            # the centre of the first window of this one, in stretched subtitle time.
            lo = min(clear[prev[1] - 1].center - prev[2], clear[a].center - level)
            hi = max(clear[prev[1] - 1].center - prev[2], clear[a].center - level)
            begin = place_step(stretched, coverage, prev[2], level, lo, hi)
            # Steps stay in time order, even across a long stretch with no lines.
            begin = max(begin, segments[-1].begin)
        segments.append(Segment(begin, level, [w for w in clear[a:b] if w not in outliers]))
    return StepMapping(scale, segments, ws, outliers)


def retime_steps(cues: list[Cue], mapping: StepMapping) -> list[Cue]:
    """Apply a StepMapping. Each line takes the offset of the stretch it starts in.

    A step backwards can make the last lines before it overlap the first lines
    after it; then the earlier line ends where the later one starts. Overlaps
    already in the file (two lines shown together) are kept, as in single mode.
    """
    begins = [s.begin for s in mapping.segments]
    placed = []
    for c in cues:
        # Rounded like align.retime, whose times place_step put the steps between.
        t = round(mapping.scale * c.start_ms) / 1000
        k = max(i for i, b in enumerate(begins) if b <= t)
        off = mapping.segments[k].offset
        start = round(mapping.scale * c.start_ms + off * 1000)
        end = round(mapping.scale * c.end_ms + off * 1000)
        if end > 0:
            placed.append((k, replace(c, start_ms=max(0, start), end_ms=end)))
    placed.sort(key=lambda kc: kc[1].start_ms)
    out = [c for _, c in placed]
    for i, (k, c) in enumerate(placed):
        # The first later line from another stretch that starts while this one is up.
        for k2, later in placed[i + 1 :]:
            if later.start_ms >= c.end_ms:
                break
            if k2 != k:
                out[i] = replace(c, end_ms=max(c.start_ms + 1, later.start_ms))
                break
    return out
