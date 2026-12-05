from pathlib import Path

from srt_aligner import srt_io
from srt_aligner.srt_io import Cue

SAMPLE = (
    "1\n00:00:01,000 --> 00:00:02,500\nHello <i>there</i>\n\n2\n00:01:02,050 --> 00:01:04,000 X1:10 X2:20\nTwo\nlines\n"
)


def test_parse_reads_times_text_and_extra() -> None:
    cues = srt_io.parse(SAMPLE)
    assert cues == [
        Cue(1000, 2500, "Hello <i>there</i>"),
        Cue(62050, 64000, "Two\nlines", " X1:10 X2:20"),
    ]


def test_render_round_trips() -> None:
    assert srt_io.render(srt_io.parse(SAMPLE)) == SAMPLE


def test_bom_crlf_and_cp1252(tmp_path: Path) -> None:
    path = tmp_path / "s.srt"
    path.write_bytes(b"\xef\xbb\xbf" + SAMPLE.replace("\n", "\r\n").encode("utf-8"))
    assert srt_io.read(path) == srt_io.parse(SAMPLE)
    path.write_bytes("1\n00:00:01,000 --> 00:00:02,000\nCoração\n".encode("cp1252"))
    assert srt_io.read(path)[0].text == "Coração"


def test_loose_files_parse() -> None:
    # No index line, dot separator, short fraction, extra blank lines.
    cues = srt_io.parse("\n\n0:00:01.5 --> 0:00:02.25\nhi\n\n\n\nnot a cue\n")
    assert cues == [Cue(1500, 2250, "hi")]


def test_retime_offset_scale_and_clamp() -> None:
    cues = [Cue(2000, 4000, "a"), Cue(4500, 7000, "b"), Cue(10000, 12000, "c")]
    assert srt_io.retime(cues, 1.0, -5.0) == [Cue(0, 2000, "b"), Cue(5000, 7000, "c")]
    assert srt_io.retime(cues, 2.0, 0.5)[0] == Cue(4500, 8500, "a")


def test_decode_reads_utf16_with_bom() -> None:
    assert srt_io.parse(srt_io.decode(SAMPLE.encode("utf-16"))) == srt_io.parse(SAMPLE)
