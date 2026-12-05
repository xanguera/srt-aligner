# srt-aligner

`srt-align` re-times an SRT subtitle file so it matches a movie's audio.

```
srt-align Movie.mkv Movie.pt.srt     # re-times it in place, keeps the download as Movie.pt.srt.orig
```

It fixes the two usual problems with downloaded subtitles:

- **A fixed offset**: every line is early or late by the same amount.
- **A speed difference**: the subtitles were made for a release at another frame
  rate (25 fps PAL against 23.976 fps film), so they drift further off as the
  movie goes on, up to 4% (about 4 minutes by the end of a 2-hour film).

It works with subtitles in any language, including a translation of the
spoken language, because it matches *when* people speak, not what they say.

## How it works

1. It reads the whole audio track once (about 30-50 s for a 2-3 hour film) and a
   voice detector (Silero, through whisper.cpp) marks
   where someone speaks.
2. It splits the time the subtitles cover into consecutive 5-minute windows
   (about 24 for a 2-hour film). For each, it slides the subtitles back and
   forth (up to 2 minutes either way) and finds where "a subtitle is on
   screen" best lines up with "someone is speaking".
3. It repeats this with the subtitles stretched by each common frame-rate
   ratio, and keeps the speed that explains the windows best.
4. It fits a staircase to the shifts: usually one flat level (one offset for
   the whole film), sometimes a few levels with a step between them. Subtitles
   made for a slightly different release can be off by one amount up to some
   point and by another after it (a logo, a longer intermission, frames lost
   at a reel change, a cut). A step is accepted only when it stands out from
   the film's own noise by a wide margin and both sides last at least 15
   minutes. Each step is placed in a gap between two lines, where the lines on
   each side fit the speech best.
5. With no step, the offset comes from 8 windows spread over the film. If the windows scatter with no clear pattern, it stops
   without writing anything (often subtitles for another film).

On five full-length films tested, two had a real step of about 0.3 s (The
Sound of Music, The Terminal), and three had none.

The result puts each subtitle's start where the speech starts. Hand-timed
files do not agree on this: the Tears of Steel subtitles appear about 0.27 s
before the speech, while all three subtitle files of The Terminal appear
about 0.3 s after it. So the tool adds no lead of its own, and a result can
differ from a hand-timed file by that much.

## Install

It needs [ffmpeg](https://ffmpeg.org) and [whisper.cpp](https://github.com/ggml-org/whisper.cpp)
(for its `whisper-vad-speech-segments` tool), and [uv](https://docs.astral.sh/uv/).

macOS:

```
brew install ffmpeg whisper-cpp uv
uv tool install git+https://github.com/xanguera/srt-aligner
```

Linux: install ffmpeg and uv from your package manager, and build whisper.cpp
from source (`cmake -B build && cmake --build build`); put
`build/bin/whisper-vad-speech-segments` on your `PATH`.

On first use it downloads the Silero voice model (885 KB, checked by its
SHA-256) into `~/.cache/whisper.cpp`. Pass `--vad-model FILE` to use a copy
you already have.

## Usage

```
srt-align MOVIE SUBS.srt [-o OUTPUT] [--lang CODE] [--dry-run]
          [--mode steps|single] [--windows 8] [--window-seconds 300]
          [--max-shift 120] [--no-drift] [--audio-track 0] [--vad-model FILE]
```

- Output defaults to the movie's name plus the language code:
  `Movie.pt.srt`. Players such as VLC list every subtitle file next to the
  movie, and only label a track with its language when the name carries the
  code. The code comes from `--lang`, else from the input's name
  (`something.pt.srt`); with neither, the output is `Movie.srt`.
- Nothing is lost by writing it. If the output exists (often the input
  itself), it is first saved as `Movie.pt.srt.orig` (then `.orig-2`, ...).
  The new name no longer ends in `.srt`, so players do not show the old file
  as one more unlabelled track.
- `--dry-run` prints what it found and writes nothing.
- `--audio-track N` picks another audio stream (0 is the first), for movies
  with several languages.
- `--no-drift` allows no frame-rate speed change.
- `--mode single` always uses one offset for the whole film. It is faster: it
  reads only 8 pieces of audio (about 12 s).
- Exit codes: 0 done, 1 could not align (or a tool failed), 2 bad input.

Sample output:

```
window at 0:03:07: shift +0.14s, score 0.45 (used)
window at 0:08:08: shift +0.04s, score 0.49 (used)
...
window at 1:53:29: shift -0.16s, score 0.67 (used)
result: 2 stretches
  from start: offset -0.03s (10 windows)
  from 0:54:12: offset -0.29s (12 windows)
wrote The terminal.pt.srt (1380 cues)
```

A window is "unclear" when it has too little speech or no clear best match.
It is then left out. At least 2 windows must agree.

## Limits

- A step needs at least 15 minutes of clear dialogue on each side. In a film
  with little dialogue (WALL-E) a step can go unnoticed, or the tool refuses.
  A second step late in a film whose last part has few clear windows can also
  be missed (seen once in testing: the last 30% stayed 0.7 s off).
- A film with very little dialogue may leave fewer than 2 clear windows. Try
  `--windows 16`.
- A clip under about 2 minutes gives windows too short to be clear. Try
  `--window-seconds 30`.
- Speeds other than the common frame-rate ratios are not tried.

## Development

```
git clone https://github.com/xanguera/srt-aligner && cd srt-aligner
uv run pytest
uv tool install pre-commit && pre-commit install
```

`scripts/evaluate.py` compares the two modes on your own films, from cached
speech; its docstring explains the input files.

## License

MIT, see `LICENSE`.
