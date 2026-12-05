import random

import pytest

from srt_aligner import align
from srt_aligner.align import AlignError, WindowShift
from srt_aligner.srt_io import Cue


def dialogue(seed: int, start: float, end: float) -> list[tuple[float, float]]:
    """Random speech turns: 0.5-4 s of talk, then 0.3-3 s of silence."""
    rng = random.Random(seed)
    t, turns = start, []
    while t < end:
        talk = rng.uniform(0.5, 4.0)
        turns.append((t, t + talk))
        t += talk + rng.uniform(0.3, 3.0)
    return turns


def cues_for(turns: list[tuple[float, float]], scale: float, offset: float) -> list[Cue]:
    """Subtitles for the turns, mistimed: subtitle time = (speech time - offset) / scale.

    Each cue stays up a little longer than the speech, as real subtitles do.
    """
    return [Cue(round((a - offset) / scale * 1000), round((b + 0.4 - offset) / scale * 1000), "x") for a, b in turns]


@pytest.mark.parametrize("true_shift", [3.42, -47.81, 0.0, 110.0])
def test_find_shift_recovers_a_known_offset(true_shift: float) -> None:
    turns = dialogue(1, 0, 4000)
    cues = cues_for(turns, 1.0, true_shift)
    speech = [(a, b) for a, b in turns if 1000 <= a < 1120]
    w = align.find_shift(speech, cues, 1000, 120, 120)
    # Subtitles linger 0.4 s past the speech, which blurs the peak a little.
    assert abs(w.shift - true_shift) <= 0.1
    assert w.score > 0.5 and w.margin > 0.1


def test_find_shift_with_no_speech_is_unclear() -> None:
    cues = cues_for(dialogue(1, 0, 400), 1.0, 0)
    w = align.find_shift([], cues, 100, 120, 120)
    assert w.score == 0 and w.margin == 0


def test_find_shift_on_unrelated_subtitles_has_no_clear_peak() -> None:
    speech = [(a, b) for a, b in dialogue(1, 0, 4000) if 1000 <= a < 1120]
    w = align.find_shift(speech, cues_for(dialogue(2, 0, 4000), 1.0, 0), 1000, 120, 300)
    assert w.score < 0.3 or w.margin < 0.05


def windows_at(*centres: float) -> list[tuple[float, float]]:
    return [(c - 60, 120.0) for c in centres]


def test_align_plain_offset() -> None:
    turns = dialogue(3, 0, 6000)
    m = align.align(turns, cues_for(turns, 1.0, -7.3), windows_at(900, 2000, 3000, 4000, 5100), 120)
    assert m.scale == 1.0 and abs(m.offset - -7.3) <= 0.1
    assert len(m.agreeing) == 5


@pytest.mark.parametrize("scale", [25 / 23.976, 23.976 / 25, 25 / 24])
def test_align_finds_a_frame_rate_change(scale: float) -> None:
    # Subtitles made for another frame rate drift by ~4%: 200+ s by the end.
    turns = dialogue(4, 0, 6000)
    m = align.align(turns, cues_for(turns, scale, 2.5), windows_at(900, 2000, 3000, 4000, 5100), 120)
    assert m.scale == pytest.approx(scale, rel=1e-4)
    assert abs(m.offset - 2.5) <= 0.1


def test_align_no_drift_only_tries_speed_one() -> None:
    turns = dialogue(4, 0, 6000)
    with pytest.raises(AlignError):
        align.align(turns, cues_for(turns, 25 / 23.976, 0), windows_at(900, 3000, 5100), 120, allow_drift=False)


def test_align_refuses_a_different_cut() -> None:
    # Second half of the film 30 s later in the subtitles: two windows say 0, two say -30.
    turns = dialogue(5, 0, 6000)
    cues = cues_for([t for t in turns if t[0] < 2500], 1.0, 0) + cues_for([t for t in turns if t[0] >= 2500], 1.0, -30)
    with pytest.raises(AlignError, match="different cut"):
        align.align(turns, cues, windows_at(900, 2000, 3500, 5100), 120)


def test_align_refuses_subtitles_of_another_film() -> None:
    with pytest.raises(AlignError):
        align.align(dialogue(6, 0, 6000), cues_for(dialogue(7, 0, 6000), 1.0, 0), windows_at(900, 3000, 5100), 120)


def test_agreeing_takes_the_largest_close_group_of_clear_windows() -> None:
    ws = [
        WindowShift(0, s, sc, mg) for s, sc, mg in [(1.0, 0.6, 0.2), (1.3, 0.5, 0.2), (9.0, 0.7, 0.3), (1.2, 0.2, 0.3)]
    ]
    assert [w.shift for w in align.agreeing(ws)] == [1.0, 1.3]
