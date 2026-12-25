"""Codec options and metadata, through Mp4Codec.encode with an in-memory store."""

from __future__ import annotations

import json
import struct
import tempfile
import zlib
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import datajoint as dj
import numpy as np
import pytest

from dj_mp4_codecs import Mp4Codec, Mp4Ref, Video, VideoFile, check_mp4, encode_mp4

from .media import MemoryBackend, decode_all, movie, packets, pattern, psnr

if TYPE_CHECKING:
    from pathlib import Path

PATH = "s/t/id=1/movie_abc123.mp4"
CONTEXT = {"schema": "s", "table": "t", "field": "movie", "config": object()}


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> MemoryBackend:
    backend = MemoryBackend()
    monkeypatch.setattr(Mp4Codec, "_build_path", lambda *_, **__: (PATH, "abc123"))
    monkeypatch.setattr(Mp4Codec, "_get_backend", lambda *_, **__: backend)
    return backend


def _insert(value: Video | VideoFile) -> dict[str, Any]:
    codec = Mp4Codec()
    codec.validate(value)
    stored: dict[str, Any] = codec.encode(
        value, key={"id": 1}, context=CONTEXT, store_name="s"
    )
    # what the database keeps is JSON
    loaded: dict[str, Any] = json.loads(json.dumps(stored))
    return loaded


def _fetch(stored: dict[str, Any]) -> Mp4Ref:
    return Mp4Codec().decode(stored, context=CONTEXT)


# Round trips


# PSNR of the decoded test pattern at the default crf (18), in dB. RGB is
# lower: 4:2:0 halves the color resolution of the pattern's color waves.
PSNR_FLOOR = {"rgb": 35.0, "gray": 40.0}


@pytest.mark.parametrize("gray", [False, True], ids=["rgb", "gray"])
def test_roundtrip_above_psnr_floor(store: MemoryBackend, gray: bool) -> None:
    frames = pattern(30, 48, 64, gray=gray)
    ref = _fetch(_insert(Video(frames, fps=30)))
    decoded = ref.load()
    assert decoded.shape == frames.shape
    assert psnr(decoded, frames) > PSNR_FLOOR["gray" if gray else "rgb"]
    assert ref.lossless is False
    assert ref.provenance == "encode"
    assert list(store.files) == [PATH]
    check_mp4(store.files[PATH])


def test_metadata(store: MemoryBackend) -> None:
    frames = pattern(10, 32, 48)
    stored = _insert(Video(frames, fps=Fraction(30000, 1001), crf=20, gop=5))
    assert stored == {
        "path": PATH,
        "store": "s",
        "dtype": "uint8",
        "shape": [10, 32, 48, 3],
        "fps": pytest.approx(29.97002997),
        "rate": "30000/1001",
        "codec": "h264",
        "profile": "high",
        "pix_fmt": "yuv420p",
        "gop": 5,
        "crf": 20,
        "provenance": "encode",
        "lossless": False,
        "retimed": False,
    }
    ref = _fetch(stored)
    assert ref.fps == Fraction(30000, 1001)
    assert (ref.gop, ref.crf, ref.poster_path, ref.poster_frame) == (5, 20, None, None)
    assert store.reads == 0


def test_remux_metadata(store: MemoryBackend) -> None:
    source = movie(40, rate=Fraction(30000, 1001), gop=15, bframes=2)
    stored = _insert(VideoFile(source))
    assert stored["provenance"] == "remux"
    assert stored["lossless"] is True
    assert stored["retimed"] is False
    assert stored["crf"] is None
    assert stored["gop"] == 15
    assert stored["rate"] == "30000/1001"
    assert stored["shape"] == [40, 32, 48, 3]
    assert stored["profile"] == "high"
    assert packets(store.files[PATH]) == packets(source)
    ref = _fetch(stored)
    np.testing.assert_array_equal(ref.load(), decode_all(source))
    assert ref.lossless


@pytest.mark.usefixtures("store")
def test_transcode_metadata() -> None:
    stored = _insert(VideoFile(movie(codec="mpeg4"), transcode=True, gop=6))
    assert (stored["provenance"], stored["lossless"]) == ("transcode", False)
    assert (stored["crf"], stored["gop"]) == (18, 6)


def test_metadata_of_earlier_versions() -> None:
    """Metadata the first release wrote: no provenance, lossless, or poster."""
    old = {
        "path": PATH, "store": None, "dtype": "uint8", "shape": [4, 2, 2],
        "fps": 30.0, "rate": "30", "codec": "h264", "profile": "high",
        "pix_fmt": "yuv420p", "gop": 30, "crf": 18,
    }  # fmt: skip
    ref = Mp4Ref(old, MemoryBackend())
    assert ref.provenance == "encode"
    assert ref.lossless is False
    assert ref.poster_path is None
    assert ref.poster_frame is None
    assert ref.retimed is False
    assert ref.fps == 30
    assert (ref.gop, ref.crf) == (30, 18)
    assert Mp4Codec().referenced_paths(old) == [(PATH, None)]
    with pytest.raises(dj.DataJointError, match="without a poster"):
        ref.poster()
    # fps alone, as a number
    assert Mp4Ref({**old, "rate": None, "fps": 29.97}, MemoryBackend()).fps == Fraction(
        2997, 100
    )


# The frame axis


@pytest.mark.parametrize("gray", [False, True], ids=["rgb", "gray"])
def test_frames_on_the_last_axis(store: MemoryBackend, gray: bool) -> None:
    frames = pattern(6, 16, 24, gray=gray)
    last = np.moveaxis(frames, 0, -1)  # (h, w, t) or (h, w, 3, t)
    stored = _insert(Video(last, fps=10, frame_axis=-1))
    assert stored["shape"] == list(frames.shape)  # stored frames first
    first = encode_mp4(Video(frames, fps=10))
    assert packets(store.files[PATH]) == packets(first)


@pytest.mark.parametrize(
    ("frames", "axis", "message"),
    [
        (
            np.zeros((48, 64, 7), np.uint8),
            0,
            r"even height and width, got 64 x 7.*frame_axis=-1",
        ),
        (
            np.zeros((48, 64, 3, 5), np.uint8),
            0,
            r"\(frames, height, width, 3\), got shape.*frame_axis=-1",
        ),
        (np.zeros((49, 64, 3, 5), np.uint8), 0, r"got shape \(49, 64, 3, 5\)$"),
        (
            np.zeros((5, 48, 64, 3), np.uint8),
            -1,
            r"\(height, width, 3, frames\) with frame_axis=-1",
        ),
        (np.zeros((48, 63, 5), np.uint8), -1, r"even height and width, got 48 x 63"),
        (np.zeros((4, 4, 4), np.uint8), 1, r"frame_axis 0 or -1"),
        (np.zeros((4, 4, 4), np.uint8), True, r"frame_axis 0 or -1"),
    ],
    ids=[
        "frames last gray",
        "frames last rgb",
        "no hint",
        "frames first",
        "odd",
        "axis 1",
        "axis bool",
    ],
)
def test_frame_axis_refusals(frames: np.ndarray, axis: int, message: str) -> None:
    with pytest.raises(dj.DataJointError, match=message):
        Mp4Codec().validate(Video(frames, fps=30, frame_axis=axis))


def test_no_hint_when_the_shape_is_fine() -> None:
    with pytest.raises(dj.DataJointError) as info:
        Mp4Codec().validate(Video(np.zeros((5, 48, 63), np.uint8), fps=30))
    assert "frame_axis" not in str(info.value)


# The poster


def _png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunks, pos = [], 8
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind, body = data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])
        assert zlib.crc32(kind + body) & 0xFFFFFFFF == crc
        chunks.append((kind, body))
        pos += 12 + length
    return chunks


@pytest.mark.parametrize(
    ("gray", "poster", "index"),
    [(False, True, 0), (True, 7, 7), (False, -1, 11)],
    ids=["first", "gray index", "last"],
)
def test_poster(store: MemoryBackend, gray: bool, poster: int, index: int) -> None:
    frames = pattern(12, 32, 48, gray=gray)
    stored = _insert(Video(frames, fps=30, poster=poster))
    png_path = "s/t/id=1/movie_abc123.png"
    assert stored["poster"] == png_path
    assert stored["poster_frame"] == index
    assert sorted(store.files) == [PATH, png_path]
    # strict: signature, IHDR, one IDAT, IEND, and nothing else
    chunks = _png_chunks(store.files[png_path])
    assert [kind for kind, _ in chunks] == [b"IHDR", b"IDAT", b"IEND"]
    width, height, depth, color, compression, filtering, interlace = struct.unpack(
        ">IIBBBBB", chunks[0][1]
    )
    assert (width, height, depth) == (48, 32, 8)
    assert color == (0 if gray else 2)
    assert (compression, filtering, interlace) == (0, 0, 0)
    # it shows the stored frame, as the movie decodes it
    ref = _fetch(stored)
    np.testing.assert_array_equal(ref.poster(), ref.frame(index))
    assert ref.poster_path == png_path
    assert ref.poster_frame == index
    # garbage collection sees both files as referenced
    assert Mp4Codec().referenced_paths(json.dumps(stored)) == [
        (PATH, "s"),
        (png_path, "s"),
    ]


@pytest.mark.usefixtures("store")
def test_poster_of_remuxed_file() -> None:
    source = movie(30, bframes=3, gop=10)
    stored = _insert(VideoFile(source, poster=12))
    ref = _fetch(stored)
    np.testing.assert_array_equal(ref.poster(), decode_all(source)[12])


@pytest.mark.parametrize("poster", [12, -13, "middle", 1.5])
def test_poster_refusals(store: MemoryBackend, poster: Any) -> None:
    with pytest.raises(dj.DataJointError, match="poster"):
        _insert(Video(pattern(12, 16, 16), fps=30, poster=poster))
    with pytest.raises(dj.DataJointError, match="poster"):
        _insert(VideoFile(movie(12), poster=poster))
    assert not store.files


@pytest.mark.parametrize(
    ("value", "retimed"),
    [
        (VideoFile(movie(5, pts=[0, 1, 2, 4, 5]), fps=30), True),
        (VideoFile(movie(12), fps=25), True),
        (VideoFile(movie(12), fps=30), False),
        (VideoFile(movie(12, rate=Fraction(30000, 1001), timescale=1000)), False),
        (VideoFile(movie(12, codec="mpeg4"), transcode=True, fps=25), True),
    ],
    ids=["variable", "other rate", "same rate", "milliseconds", "transcode"],
)
def test_retimed_metadata(
    store: MemoryBackend, value: VideoFile, retimed: bool
) -> None:
    stored = _insert(value)
    assert stored["retimed"] is retimed
    assert _fetch(stored).retimed is retimed
    assert stored["lossless"] is (stored["provenance"] == "remux")
    assert list(store.files) == [PATH]


@pytest.mark.parametrize("transcode", [False, True])
def test_poster_out_of_range_refused_before_writing(
    store: MemoryBackend, monkeypatch: pytest.MonkeyPatch, transcode: bool
) -> None:
    from dj_mp4_codecs import _write  # noqa: PLC0415

    def unexpected(*_: object) -> None:
        msg = "wrote the movie before checking the poster"
        raise AssertionError(msg)

    monkeypatch.setattr(_write, "_remux", unexpected)
    monkeypatch.setattr(_write, "_transcode", unexpected)
    for poster in (12, -13, 10**6):
        value = VideoFile(movie(12), poster=poster, transcode=transcode)
        with pytest.raises(dj.DataJointError, match="out of range for 12 frames"):
            _insert(value)
        with pytest.raises(dj.DataJointError, match="out of range for 12 frames"):
            encode_mp4(value)
    assert not store.files


@pytest.mark.parametrize("poster", [None, False])
def test_no_poster(store: MemoryBackend, poster: bool | None) -> None:
    stored = _insert(Video(pattern(4, 16, 16), fps=30, poster=poster))
    assert "poster" not in stored
    assert list(store.files) == [PATH]


def test_referenced_paths_of_other_values() -> None:
    codec = Mp4Codec()
    assert codec.referenced_paths(None) == []
    assert codec.referenced_paths("not json") == []
    assert codec.referenced_paths({"no": "path"}) == []
    assert codec.referenced_paths({"path": "a.mp4", "store": "x", "poster": None}) == [
        ("a.mp4", "x")
    ]


# Temporary files


def test_temporary_files_are_removed(
    store: MemoryBackend, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    _insert(Video(pattern(4, 16, 16), fps=30, poster=True))
    _insert(VideoFile(movie(4)))
    encode_mp4(Video(pattern(4, 16, 16), fps=30))
    with pytest.raises(dj.DataJointError):
        _insert(VideoFile(movie(4, codec="mpeg4")))

    def fail(*_: object) -> None:
        msg = "upload failed"
        raise OSError(msg)

    monkeypatch.setattr(store, "put_file", fail)
    with pytest.raises(OSError, match="upload failed"):
        _insert(Video(pattern(4, 16, 16), fps=30))
    assert list(tmp_path.iterdir()) == []


def test_poster_reader_refuses_other_pngs() -> None:
    from dj_mp4_codecs import _png  # noqa: PLC0415

    good = _png.encode_png(pattern(1, 4, 6)[0])
    np.testing.assert_array_equal(_png.decode_png(good), pattern(1, 4, 6)[0])
    bad_crc = good[:-5] + bytes([good[-5] ^ 1]) + good[-4:]
    extra = good[:33] + _png._chunk(b"tEXt", b"a\x00b") + good[33:]
    for data in [b"GIF89a", good[:20], bad_crc, extra]:
        with pytest.raises(dj.DataJointError, match="poster is not a PNG"):
            _png.decode_png(data)
    with pytest.raises(dj.DataJointError, match="uint8 gray or RGB"):
        _png.encode_png(np.zeros((2, 2), np.uint16))
