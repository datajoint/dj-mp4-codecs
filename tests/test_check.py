"""check_mp4: the output format, checked from a file's leading bytes."""

from __future__ import annotations

import random
import struct
from typing import Any

import av
import datajoint as dj
import numpy as np
import pytest

from dj_mp4_codecs import (
    Mp4FormatError,
    Mp4IncompleteError,
    Video,
    VideoFile,
    check_mp4,
    encode_mp4,
)

from .media import hevc_movie, moov_end, movie, needs_x265, pattern

GOOD = encode_mp4(Video(pattern(12, 32, 48), fps=30))


def _patch(data: bytes, old: bytes, new: bytes) -> bytes:
    assert data.count(old) == 1
    return data.replace(old, new)


# Files that pass


@pytest.mark.parametrize(
    "value",
    [
        Video(pattern(12, 32, 48), fps=30),
        Video(pattern(12, 32, 48, gray=True), fps=30),
        Video(pattern(3, 2, 2), fps=1),
        Video(pattern(40, 16, 16), fps=30, gop=1),
        VideoFile(movie(60, bframes=3, gop=25)),
        VideoFile(movie(fmt="mov")),
        VideoFile(movie(pix_fmt="yuv444p"), transcode=True),
    ],
    ids=[
        "rgb",
        "gray",
        "2x2",
        "all keyframes",
        "remux b-frames",
        "remux mov",
        "transcode",
    ],
)
def test_written_files_pass(value: Video | VideoFile) -> None:
    check_mp4(encode_mp4(value))


def test_prefix_through_moov_is_enough() -> None:
    end = moov_end(GOOD)
    check_mp4(GOOD[:end])
    check_mp4(bytearray(GOOD[:end]))
    check_mp4(memoryview(GOOD)[:end])


def test_files_from_other_writers_that_fit_pass() -> None:
    # a plain libx264 MP4 written with faststart: the format allows B-frames
    check_mp4(movie(bframes=2))


# Prefixes too short to decide


@pytest.mark.parametrize("length", [0, 3, 8, 20, 40, -1])
def test_truncated_says_so(length: int) -> None:
    end = moov_end(GOOD)
    head = GOOD[: end - 1] if length == -1 else GOOD[:length]
    with pytest.raises(Mp4IncompleteError, match="the bytes end") as info:
        check_mp4(head)
    assert info.value.needed is not None
    assert info.value.needed > len(head)


def test_needed_reaches_the_end_of_moov() -> None:
    end = moov_end(GOOD)
    head = GOOD[:100]
    while len(head) < end:
        with pytest.raises(Mp4IncompleteError) as info:
            check_mp4(head)
        assert info.value.needed is not None
        head = GOOD[: info.value.needed]
    assert len(head) == end
    check_mp4(head)


def test_incomplete_is_a_format_error() -> None:
    assert issubclass(Mp4IncompleteError, Mp4FormatError)
    assert issubclass(Mp4FormatError, ValueError)
    assert issubclass(Mp4FormatError, dj.DataJointError)


# Files that fail, each naming the broken invariant


def _broken() -> list[Any]:
    return [
        pytest.param(
            movie(faststart=False),
            r"fast start: mdat comes before moov",
            id="mdat before moov",
        ),
        pytest.param(
            movie(audio=True), r"one video track: moov holds 2 tracks", id="audio track"
        ),
        pytest.param(
            movie(audio_only=True),
            r"one video track: the track's handler is 'soun'",
            id="audio only",
        ),
        pytest.param(
            movie(videos=2),
            r"one video track: moov holds 2 tracks",
            id="two video tracks",
        ),
        pytest.param(
            hevc_movie(),
            r"H\.264: the sample entry is 'hev1': HEVC",
            id="hevc",
            marks=needs_x265,
        ),
        pytest.param(
            _patch(GOOD, b"avc1\x00", b"hvc1\x00"),
            r"H\.264: the sample entry is 'hvc1': HEVC",
            id="hvc1 entry",
        ),
        pytest.param(movie(codec="mpeg4"), r"H\.264: .*'mp4v'", id="mpeg4"),
        pytest.param(
            movie(pix_fmt="yuv422p"),
            r"4:2:0, 8 bits: chroma_format_idc is 2, 4:2:2",
            id="4:2:2",
        ),
        pytest.param(
            movie(pix_fmt="yuv444p"),
            r"4:2:0, 8 bits: chroma_format_idc is 3",
            id="4:4:4",
        ),
        pytest.param(
            movie(pix_fmt="yuv420p10le"), r"4:2:0, 8 bits: 10-bit luma", id="10-bit"
        ),
        pytest.param(
            movie(5, pts=[0, 1, 2, 4, 5]),
            r"constant frame rate: stts holds 3 entries",
            id="variable rate",
        ),
        pytest.param(
            movie(fmt="mov"), r"file type first: major brand 'qt  '", id="mov brand"
        ),
        pytest.param(
            b"\x00\x00\x00\x08free" + GOOD,
            r"file type first: the first box is 'free'",
            id="ftyp not first",
        ),
        pytest.param(
            GOOD[:8] + b"mp42" + GOOD[12:],
            r"file type first: major brand 'mp42'",
            id="major brand",
        ),
        pytest.param(
            _odd_width(GOOD),
            r"even height and width: the SPS says 48 x 32, the sample entry 47 x 32",
            id="odd width",
        ),
        pytest.param(
            _extra_box(GOOD),
            r"fast start: box 'uuid' lies between ftyp and moov",
            id="box before moov",
        ),
    ]


def _odd_width(data: bytes) -> bytes:
    # the avc1 sample entry's width is 24 bytes into its body
    at = data.index(b"avc1\x00") + 4 + 24
    (width,) = struct.unpack(">H", data[at : at + 2])
    return data[:at] + struct.pack(">H", width - 1) + data[at + 2 :]


def _extra_box(data: bytes) -> bytes:
    (size,) = struct.unpack(">I", data[:4])
    return data[:size] + struct.pack(">I", 16) + b"uuid" + bytes(8) + data[size:]


@pytest.mark.parametrize(("data", "message"), _broken())
def test_broken_files_fail(data: bytes, message: str) -> None:
    with pytest.raises(Mp4FormatError, match=message) as info:
        check_mp4(data)
    assert not isinstance(info.value, Mp4IncompleteError)
    assert str(info.value).startswith("not a strict <mp4> file: ")


@pytest.mark.parametrize(
    "data",
    [b"hello world, not a movie", b"\x00" * 64, bytes(range(256)) * 4, b"\xff" * 9],
)
def test_garbage_fails(data: bytes) -> None:
    with pytest.raises(Mp4FormatError):
        check_mp4(data)


def test_not_bytes() -> None:
    with pytest.raises(TypeError, match="needs bytes"):
        check_mp4("ftyp")  # type: ignore[arg-type]


def test_mutations_raise_only_format_errors() -> None:
    """Random damage to a good prefix: passes, or raises Mp4FormatError, nothing else."""
    rng = random.Random(1)
    head = GOOD[: moov_end(GOOD)]
    outcomes = set()
    for _ in range(3000):
        data = bytearray(head)
        for _ in range(rng.randint(1, 4)):
            data[rng.randrange(len(data))] = rng.randrange(256)
        cut = rng.choice([len(data), rng.randrange(len(data) + 1)])
        try:
            check_mp4(bytes(data[:cut]))
            outcomes.add("pass")
        except Mp4FormatError as error:
            outcomes.add(type(error).__name__)
    assert {"Mp4FormatError", "Mp4IncompleteError"} <= outcomes


def test_random_bytes_raise_only_format_errors() -> None:
    rng = np.random.default_rng(2)
    for _ in range(500):
        data = rng.integers(0, 256, rng.integers(0, 200), dtype=np.uint8).tobytes()
        prefix = GOOD[:16] if rng.random() < 0.5 else b""
        with pytest.raises(Mp4FormatError):
            check_mp4(prefix + data)


def test_check_needs_no_av(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys  # noqa: PLC0415

    monkeypatch.setitem(sys.modules, "av", None)
    check_mp4(GOOD)
    assert av is not None
