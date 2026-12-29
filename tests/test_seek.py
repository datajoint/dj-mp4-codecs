"""
Random access: frame(i) and frames(a, b) equal the same frames of a full decode.

The full decode is PyAV's own, frame after frame from the start of the file
(``decode_all``, ``decode_gray``), not the codec's reader.
"""

from __future__ import annotations

import functools
import io
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import av
import numpy as np
import pytest

from dj_mp4_codecs import Mp4Ref, Video, VideoFile, _read, encode_mp4, read_frames

from .media import (
    MemoryBackend,
    b_frames,
    decode_all,
    decode_gray,
    movie,
    pattern,
)

if TYPE_CHECKING:
    from collections.abc import Callable

COUNT = 600


@functools.lru_cache
def _shape(mp4: bytes) -> tuple[int, ...]:
    return decode_all(mp4).shape


def _ref(mp4: bytes, rate: Fraction, gray: bool = False) -> Mp4Ref:
    shape = list(_shape(mp4)[:3]) if gray else list(_shape(mp4))
    meta = {"path": "m.mp4", "store": None, "dtype": "uint8", "shape": shape,
            "fps": float(rate), "rate": str(rate)}  # fmt: skip
    return Mp4Ref(meta, MemoryBackend({"m.mp4": mp4}))


def _ranges(keyframes: list[int], count: int) -> list[tuple[int, int]]:
    """First and last frames, frames at and around keyframes, and ranges across them."""
    ranges = {(0, 1), (count - 1, count), (0, count), (count - 3, count)}
    for key in keyframes:
        for at in (key - 2, key - 1, key, key + 1, key + 2):
            if 0 <= at < count:
                ranges.add((at, at + 1))
        if 0 < key < count:
            ranges.update(
                {
                    (max(0, key - 5), min(count, key + 5)),
                    (max(0, key - 1), min(count, key + 1)),
                }
            )
    if len(keyframes) > 1:
        ranges.add((keyframes[0] + 1, min(count, keyframes[-1] + 3)))
    return sorted(ranges)


SOURCES: dict[str, tuple[Callable[[], bytes], Fraction, list[int]]] = {
    # the codec's own encoding: no B-frames, a keyframe every `gop` frames
    "encode gop 250": (
        lambda: encode_mp4(
            Video(pattern(COUNT, 16, 32), fps=Fraction(30000, 1001), gop=250)
        ),
        Fraction(30000, 1001),
        [0, 250, 500],
    ),
    # remuxed sources with B-frames and long keyframe intervals
    "remux b-frames gop 250": (
        lambda: encode_mp4(VideoFile(movie(COUNT, 16, 32, gop=250, bframes=3))),
        Fraction(30),
        [0, 250, 500],
    ),
    "remux b-frames gop 100 ntsc": (
        lambda: encode_mp4(
            VideoFile(
                movie(COUNT, 16, 32, gop=100, bframes=2, rate=Fraction(30000, 1001))
            )
        ),
        Fraction(30000, 1001),
        list(range(0, COUNT, 100)),
    ),
    "remux b-frames gop 250 ntsc": (
        lambda: encode_mp4(
            VideoFile(
                movie(COUNT, 16, 32, gop=250, bframes=3, rate=Fraction(30000, 1001))
            )
        ),
        Fraction(30000, 1001),
        [0, 250, 500],
    ),
    "remux open gop ntsc": (
        lambda: encode_mp4(
            VideoFile(
                movie(
                    COUNT,
                    16,
                    32,
                    gop=120,
                    bframes=3,
                    open_gop=True,
                    rate=Fraction(30000, 1001),
                )
            )
        ),
        Fraction(30000, 1001),
        list(range(0, COUNT, 120)),
    ),
    "remux open gop": (
        lambda: encode_mp4(
            VideoFile(movie(COUNT, 16, 32, gop=120, bframes=3, open_gop=True))
        ),
        Fraction(30),
        list(range(0, COUNT, 120)),
    ),
}


@pytest.fixture(scope="module", params=list(SOURCES))
def case(
    request: pytest.FixtureRequest,
) -> tuple[bytes, Fraction, list[int], np.ndarray]:
    make, rate, keyframes = SOURCES[request.param]
    mp4 = make()
    # the remuxed sources are there for their B-frames: check they have them
    assert (b_frames(mp4) > 0) == request.param.startswith("remux")
    return mp4, rate, keyframes, decode_all(mp4)


def test_frames_equal_full_decode(
    case: tuple[bytes, Fraction, list[int], np.ndarray],
) -> None:
    mp4, rate, keyframes, full = case
    ref = _ref(mp4, rate)
    assert full.shape[0] == COUNT
    for start, stop in _ranges(keyframes, COUNT):
        np.testing.assert_array_equal(
            ref.frames(start, stop), full[start:stop], err_msg=f"{start}:{stop}"
        )


def test_frame_equals_full_decode(
    case: tuple[bytes, Fraction, list[int], np.ndarray],
) -> None:
    mp4, rate, keyframes, full = case
    ref = _ref(mp4, rate)
    for index in sorted(
        {
            0,
            1,
            COUNT - 1,
            -1,
            *(k + d for k in keyframes for d in (-1, 0, 1) if 0 <= k + d < COUNT),
        }
    ):
        np.testing.assert_array_equal(ref.frame(index), full[index], err_msg=str(index))
        np.testing.assert_array_equal(ref[index], full[index])


def test_slices_equal_full_decode(
    case: tuple[bytes, Fraction, list[int], np.ndarray],
) -> None:
    mp4, rate, _, full = case
    ref = _ref(mp4, rate)
    np.testing.assert_array_equal(ref[245:255], full[245:255])
    np.testing.assert_array_equal(ref[240:520:20], full[240:520:20])
    np.testing.assert_array_equal(ref[-5:], full[-5:])
    np.testing.assert_array_equal(np.asarray(ref), full)


@pytest.mark.parametrize("chunk", [1, 37, 250, 251])
def test_chunked_reads_equal_full_decode(
    case: tuple[bytes, Fraction, list[int], np.ndarray], chunk: int
) -> None:
    """Reading the whole video in consecutive chunks, each from a fresh reference."""
    mp4, rate, _, full = case
    if chunk == 1:  # frame by frame is slow: 2 frames from every 7th on
        starts = range(0, COUNT, 7)
        for start in starts:
            stop = min(start + 2, COUNT)
            np.testing.assert_array_equal(
                _ref(mp4, rate).frames(start, stop),
                full[start:stop],
                err_msg=str(start),
            )
        return
    parts = [_ref(mp4, rate).frames(a, a + chunk) for a in range(0, COUNT, chunk)]
    np.testing.assert_array_equal(np.concatenate(parts), full)
    # and from one reference, which keeps nothing between reads
    ref = _ref(mp4, rate)
    parts = [ref.frames(a, a + chunk) for a in range(0, COUNT, chunk)]
    assert not ref.is_loaded
    np.testing.assert_array_equal(np.concatenate(parts), full)


@pytest.mark.parametrize("rate", [Fraction(25), Fraction(30000, 1001)])
def test_gray_seek(rate: Fraction) -> None:
    frames = pattern(300, 16, 32, gray=True)
    mp4 = encode_mp4(Video(frames, fps=rate, gop=250))
    full = decode_gray(mp4)  # PyAV's own decode, not the reader
    assert full.shape == frames.shape
    ranges = [(0, 1), (249, 251), (250, 251), (299, 300), (100, 260), (0, 300)]
    for start, stop in ranges:
        fresh = _ref(mp4, rate, gray=True)
        np.testing.assert_array_equal(fresh.frames(start, stop), full[start:stop])
    ref = _ref(mp4, rate, gray=True)
    for index in (0, 1, 249, 250, 251, 299, -1):
        np.testing.assert_array_equal(ref.frame(index), full[index])


class _LateSeek:
    """A container whose first seek lands `shift` ticks later than asked."""

    def __init__(self, container: Any, shift: int) -> None:
        self.container = container
        self.shift = shift
        self.seeks: list[int] = []

    def seek(self, offset: int, **options: Any) -> None:
        late = self.shift if not self.seeks else 0
        self.seeks.append(offset)
        self.container.seek(offset + late, **options)

    def demux(self, stream: Any) -> Any:
        return self.container.demux(stream)


@pytest.mark.parametrize(
    ("start", "stop"), [(245, 255), (249, 250), (10, 20), (499, 520)]
)
def test_read_recovers_from_a_late_seek(
    case: tuple[bytes, Fraction, list[int], np.ndarray], start: int, stop: int
) -> None:
    """If the demuxer lands on a keyframe after `start`, the read seeks further back."""
    mp4, rate, _, full = case
    with av.open(io.BytesIO(mp4)) as container:
        stream = container.streams.video[0]
        late = _LateSeek(container, round(Fraction(300) / rate / stream.time_base))
        images = _read._decode_range(late, stream, start, stop, rate, False)
    if start == 10:  # 300 frames late is past a keyframe in every case
        assert len(late.seeks) > 1
    np.testing.assert_array_equal(np.stack(images), full[start:stop])


def test_intra_refresh_reads_every_frame() -> None:
    """Its keyframes are recovery points: the frames right after them do not decode."""
    source = movie(120, 32, 48, gop=30, x264="intra-refresh=1")
    mp4 = encode_mp4(VideoFile(source))
    full = decode_all(source)
    ref = _ref(mp4, Fraction(30))
    for index in range(120):
        np.testing.assert_array_equal(ref.frame(index), full[index], err_msg=str(index))
    np.testing.assert_array_equal(ref.frames(40, 70), full[40:70])


@pytest.mark.parametrize("bframes", [0, 3])
@pytest.mark.parametrize("open_gop", [False, True])
def test_a_read_decodes_at_most_a_keyframe_interval_more(
    bframes: int, open_gop: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    gop, count = 30, 120
    source = movie(count, 16, 32, gop=gop, bframes=bframes, open_gop=open_gop)
    mp4 = encode_mp4(VideoFile(source))
    decoded = 0

    class Packet:
        def __init__(self, packet: Any) -> None:
            self.packet, self.pts = packet, packet.pts

        def decode(self) -> Any:
            nonlocal decoded
            for frame in self.packet.decode():
                decoded += 1
                yield frame

    class Container:
        def __init__(self, container: Any) -> None:
            self.container, self.seek = container, container.seek

        def demux(self, stream: Any) -> Any:
            return map(Packet, self.container.demux(stream))

    original = _read._decode_range
    monkeypatch.setattr(
        _read, "_decode_range", lambda c, *args: original(Container(c), *args)
    )
    extra = []
    for length in (1, 7, gop):
        for start in range(count - length + 1):
            decoded = 0
            read_frames(mp4, start, start + length, fps=30, gray=False)
            extra.append(decoded - length)
    assert max(extra) <= gop - 1 + bframes * open_gop
