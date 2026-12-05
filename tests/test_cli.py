import shutil
import subprocess
from pathlib import Path

import pytest

from srt_aligner import cli, media, srt_io
from srt_aligner.srt_io import Cue


def test_output_path_default_and_explicit(tmp_path: Path) -> None:
    movie, subs = tmp_path / "Film.mkv", tmp_path / "other.srt"
    assert cli.output_path(movie, subs, None, None) == (tmp_path / "Film.srt", None)
    assert cli.output_path(movie, subs, tmp_path / "x.srt", "pt") == (tmp_path / "x.srt", None)


@pytest.mark.parametrize(
    ("name", "lang", "want"),
    [
        ("Film.pt.srt", None, "Film.pt.srt"),
        ("download.pt-BR.srt", None, "Film.pt-BR.srt"),
        ("Film(Eng).srt", None, "Film.srt"),
        ("Film.1080p.srt", None, "Film.srt"),
        ("Film(Eng).srt", "en", "Film.en.srt"),
        ("Film.pt.srt", "por", "Film.por.srt"),
    ],
)
def test_output_name_carries_the_language_code(tmp_path: Path, name: str, lang: str | None, want: str) -> None:
    out, _ = cli.output_path(tmp_path / "Film.avi", tmp_path / name, None, lang)
    assert out == tmp_path / want


def test_output_that_exists_is_saved_where_players_do_not_load_it(tmp_path: Path) -> None:
    movie, subs = tmp_path / "Film.mkv", tmp_path / "Film.pt.srt"
    subs.write_text("download", encoding="utf-8")
    assert cli.output_path(movie, subs, None, None) == (subs, tmp_path / "Film.pt.srt.orig")
    (tmp_path / "Film.pt.srt.orig").write_text("first", encoding="utf-8")
    assert cli.output_path(movie, subs, None, None) == (subs, tmp_path / "Film.pt.srt.orig-2")


def test_windows_cover_the_subtitles_not_the_credits() -> None:
    # Subtitles from 100 s to 5100 s of a 7000 s film with long end credits.
    ws = cli.windows(100, 5100, 7000, 3, 120)
    assert [round(s + n / 2) for s, n in ws] == [600, 2600, 4600]
    assert all(n == 120 for _, n in ws)


def test_windows_shrink_on_a_short_film() -> None:
    # 12-minute film, subtitles over 600 s: 300 s windows would overlap, so
    # they shrink to a third of the span and there are 3 of them.
    ws = cli.windows(60, 660, 734, 8, 300)
    assert len(ws) == 3 and all(n == 200 for _, n in ws)
    # A film shorter than one window gives one window, not copies of it.
    assert cli.windows(0, 20, 20, 3, 120) == [(0.0, 20)]


def test_output_path_same_file_in_another_case(tmp_path: Path) -> None:
    subs = tmp_path / "Film.SRT"
    subs.write_text("x", encoding="utf-8")
    if not (tmp_path / "Film.srt").exists():
        pytest.skip("case-sensitive file system")
    _, backup = cli.output_path(tmp_path / "Film.mkv", subs, None, None)
    assert backup == tmp_path / "Film.srt.orig"


def test_vad_output_is_in_hundredths_of_a_second() -> None:
    text = (
        "Detected 2 speech segments:\n"
        "Speech segment 0: start = 275.00, end = 371.00\n"
        "Speech segment 1: start = 1648.00, end = 1795.00\n"
    )
    assert media.parse_vad_output(text) == [(2.75, 3.71), (16.48, 17.95)]


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def make_clip(path: Path, seconds: int) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-c:a", "aac", str(path)],
        check=True,
    )  # fmt: skip


@needs_ffmpeg
def test_end_to_end_with_fake_voice_detector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real ffmpeg and ffprobe, a fake voice detector that hears speech 2 s after each cue."""
    movie = tmp_path / "Film.m4a"
    make_clip(movie, 60)
    cues = [Cue(t * 1000, t * 1000 + 1500, "x") for t in (1, 4, 6, 11, 13, 19, 22, 27, 31, 34, 40, 44, 49, 52)]
    subs = tmp_path / "Film.srt"
    srt_io.write(subs, cues)

    starts: dict[Path, float] = {}
    real_extract = media.extract_audio

    def extract(movie: Path, start: float, length: float, track: int, out: Path) -> None:
        starts[out] = start
        real_extract(movie, start, length, track, out)

    def fake_detect(wav: Path, model: Path) -> list[tuple[float, float]]:
        # Times are relative to the window, like the real detector's.
        s = starts[wav]
        heard = [(c.start_ms / 1000 + 2, c.end_ms / 1000 + 2) for c in cues]
        return [(a - s, b - s) for a, b in heard if a >= s]

    monkeypatch.setattr(media, "extract_audio", extract)
    monkeypatch.setattr(media, "detect_speech", fake_detect)
    monkeypatch.setattr(media, "vad_model", lambda: Path("/fake/model.bin"))
    assert cli.main([str(movie), str(subs), "--window-seconds", "20", "--max-shift", "8"]) == 0
    out = srt_io.read(subs)
    # Within one timeline step (10 ms) of the true 2 s shift.
    assert all(abs(a.start_ms - b.start_ms - 2000) <= 10 for a, b in zip(out, cues, strict=True))
    assert srt_io.read(tmp_path / "Film.srt.orig") == cues


def test_max_shift_must_leave_room_for_a_rival_match() -> None:
    # With no shift more than RIVAL_AWAY from the best, every window would look clear.
    with pytest.raises(SystemExit):
        cli.parse_args(["Film.mkv", "Film.srt", "--max-shift", "3"])
    assert cli.parse_args(["Film.mkv", "Film.srt", "--max-shift", "4"]).max_shift == 4


def test_windows_on_a_zero_length_file_do_not_crash() -> None:
    assert cli.windows(0, 100, 0, 3, 120) == [(0.0, 0)]


def test_vad_model_downloads_once_and_checks_the_hash(tmp_path: Path) -> None:
    src = tmp_path / "src" / "model.bin"
    src.parent.mkdir()
    src.write_bytes(b"model bytes")
    sha = media._sha256(src)
    cache = tmp_path / "cache"
    path = media.vad_model(src.as_uri(), sha, cache)
    assert path == cache / "model.bin" and path.read_bytes() == b"model bytes"
    src.unlink()  # a second call must not download again
    assert media.vad_model(src.as_uri(), sha, cache) == path


def test_vad_model_with_a_wrong_hash_keeps_nothing(tmp_path: Path) -> None:
    src = tmp_path / "model.bin"
    src.write_bytes(b"tampered")
    cache = tmp_path / "cache"
    with pytest.raises(media.ToolError, match="failed its check"):
        media.vad_model(src.as_uri(), "0" * 64, cache)
    assert list(cache.iterdir()) == []


def test_a_missing_vad_model_file_is_bad_input(tmp_path: Path) -> None:
    movie, subs = tmp_path / "m.mkv", tmp_path / "s.srt"
    movie.write_bytes(b"")
    subs.write_text("1\n00:00:01,000 --> 00:00:02,000\nhi\n", encoding="utf-8")
    assert cli.main([str(movie), str(subs), "--vad-model", str(tmp_path / "nope.bin")]) == 2
