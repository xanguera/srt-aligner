import random

import pytest

from srt_aligner import align, steps
from srt_aligner.srt_io import Cue
from srt_aligner.steps import Segment, StepMapping


def noisy(levels: list[tuple[int, float]], seed: int = 1, sd: float = 0.1) -> list[float]:
    rng = random.Random(seed)
    return [level + rng.gauss(0, sd) for count, level in levels for _ in range(count)]


def test_noise_alone_makes_no_step() -> None:
    for seed in range(20):
        assert len(steps.staircase(noisy([(24, -0.3)], seed))) == 1


def test_one_step_is_found_where_it_is() -> None:
    pieces = steps.staircase(noisy([(8, -0.6), (16, -1.0)]))
    assert [(a, b) for a, b, _ in pieces] == [(0, 8), (8, 24)]
    assert pieces[0][2] == pytest.approx(-0.6, abs=0.1) and pieces[1][2] == pytest.approx(-1.0, abs=0.1)


def test_two_steps() -> None:
    pieces = steps.staircase(noisy([(7, 0.0), (9, 1.0), (8, 0.3)]))
    assert [(a, b) for a, b, _ in pieces] == [(0, 7), (7, 16), (16, 24)]


def test_a_step_smaller_than_min_step_is_merged() -> None:
    assert len(steps.staircase(noisy([(12, 0.0), (12, 0.15)], sd=0.02))) == 1


def test_two_odd_windows_are_not_a_stretch() -> None:
    # Fewer than MIN_SEGMENT windows can never form their own stretch.
    shifts = noisy([(10, 0.0)]) + [30.0, 30.1] + noisy([(10, 0.0)], seed=2)
    assert len(steps.staircase(shifts)) == 1


def test_too_few_windows_for_a_step() -> None:
    assert len(steps.staircase([0.0, 0.0, 1.0, 1.0, 1.0])) == 1


def test_place_step_finds_the_gap_where_the_offset_changes() -> None:
    # Lines every 5 s; the film runs 0.5 s behind the subtitles up to 100 s and
    # 1.5 s behind after. The step belongs between the lines at 95 s and 100 s.
    cues = [Cue(t * 1000, t * 1000 + 2000, "x") for t in range(0, 200, 5)]
    speech = [(c.start_ms / 1000 + (0.5 if c.start_ms < 100_000 else 1.5), c.end_ms / 1000 + 0.5) for c in cues]
    begin = steps.place_step(cues, steps._Coverage(speech), 0.5, 1.5, 60, 140)
    assert 97 < begin < 100


def test_retime_steps_applies_each_offset_and_cuts_overlaps() -> None:
    cues = [Cue(1000, 3000, "a"), Cue(9000, 11000, "b"), Cue(12000, 14000, "c")]
    mapping = StepMapping(1.0, [Segment(float("-inf"), 0.0, []), Segment(10.0, -2.0, [])], [], [])
    # "c" starts after the step at 10 s: moved 2 s earlier, to 10-12 s. "b" starts
    # before it and keeps its time, so it now ends where "c" starts.
    assert steps.retime_steps(cues, mapping) == [Cue(1000, 3000, "a"), Cue(9000, 10000, "b"), Cue(10000, 12000, "c")]


def dialogue(seed: int, end: float) -> list[tuple[float, float]]:
    rng = random.Random(seed)
    t, turns = 0.0, []
    while t < end:
        talk = rng.uniform(0.5, 4.0)
        turns.append((t, t + talk))
        t += talk + rng.uniform(0.3, 3.0)
    return turns


def subtitles(turns: list[tuple[float, float]], shift_at: float, before: float, after: float) -> list[Cue]:
    """Subtitles for the turns, `before` s early up to shift_at and `after` s early from then on."""
    out = []
    for a, b in turns:
        off = before if a < shift_at else after
        out.append(Cue(round((a - off) * 1000), round((b + 0.3 - off) * 1000), "x"))
    return out


def test_align_steps_finds_a_real_step() -> None:
    turns = dialogue(3, 7200)
    cues = subtitles(turns, 3000, 0.6, 1.6)
    m = steps.align_steps(turns, cues, [(s, 300) for s in (600, 2400, 4200, 6000)], 0, 7200, 7200, 120)
    assert isinstance(m, StepMapping)
    assert [round(s.offset, 1) for s in m.segments] == [0.6, 1.6]
    out = steps.retime_steps(cues, m)
    errors = [abs(c.start_ms / 1000 - a) for c, (a, _) in zip(out, turns, strict=True)]
    assert sorted(errors)[int(0.95 * len(errors))] <= 0.1


def test_align_steps_without_a_step_is_the_single_offset_answer() -> None:
    turns = dialogue(4, 7200)
    cues = subtitles(turns, 9999, -2.0, -2.0)
    spans = [(s, 300.0) for s in (600, 2400, 4200, 6000)]
    m = steps.align_steps(turns, cues, spans, 0, 7200, 7200, 120)
    assert m == align.align(turns, cues, spans, 120)


def test_retime_steps_keeps_overlaps_the_step_did_not_make() -> None:
    # A sign on screen while someone speaks, and two lines shown together: both
    # overlaps are in the original file, far from the step. Only a step's own
    # overlaps are cut, as single mode keeps the rest.
    cues = [Cue(1000, 5000, "sign"), Cue(2000, 3000, "a"), Cue(20000, 22000, "top"), Cue(20000, 22000, "bottom")]
    mapping = StepMapping(1.0, [Segment(float("-inf"), 0.0, []), Segment(10.0, 0.5, [])], [], [])
    shifted = [Cue(20500, 22500, "top"), Cue(20500, 22500, "bottom")]
    assert steps.retime_steps(cues, mapping) == cues[:2] + shifted


def test_place_step_after_an_overlapping_line_still_moves_the_next_line() -> None:
    # Speech fits `after` for every line in range. The line before the range
    # (8-14 s) overlaps the first one in it (11-12 s); the step must still fall
    # at or before 11 s, so that line takes `after`.
    cues = [Cue(0, 1000, "x"), Cue(8000, 14000, "x"), Cue(11000, 12000, "x"), Cue(15000, 16000, "x")]
    speech = [(c.start_ms / 1000 + 1.0, c.end_ms / 1000 + 1.0) for c in cues[2:]]
    begin = steps.place_step(cues, steps._Coverage(speech), 0.0, 1.0, 10, 20)
    assert 8 < begin <= 11


def test_retime_steps_compares_steps_with_rounded_stretched_times() -> None:
    # place_step works on align.retime's times, rounded to the millisecond, and
    # can put a step exactly at a line's start. That line must take the new offset.
    scale = 25 / 23.976
    start = next(ms for ms in range(1000, 2000) if (scale * ms) % 1 >= 0.5)
    begin = round(scale * start) / 1000
    cues = [Cue(0, 500, "a"), Cue(start, start + 500, "b")]
    mapping = StepMapping(scale, [Segment(float("-inf"), 0.0, []), Segment(begin, 1.0, [])], [], [])
    assert steps.retime_steps(cues, mapping)[1].start_ms == round(scale * start) + 1000


def test_steps_stay_in_time_order() -> None:
    # A later step placed before the previous one would let lines skip a stretch.
    cues = [Cue(t * 1000, t * 1000 + 1000, "x") for t in range(0, 100, 10)]
    mapping = StepMapping(
        1.0, [Segment(float("-inf"), 0.0, []), Segment(50.0, 1.0, []), Segment(50.0, 2.0, [])], [], []
    )
    out = steps.retime_steps(cues, mapping)
    assert [c.start_ms - o.start_ms for c, o in zip(out, cues, strict=True)] == [0] * 5 + [2000] * 5
