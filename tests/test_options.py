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
    import io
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
        "size": len(store.files[PATH]),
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
    assert ref.rate == ref.fps
    assert isinstance(ref.rate, Fraction)
    assert (ref.gop, ref.crf, ref.poster_path, ref.poster_frame) == (5, 20, None, None)
    assert ref.metadata == stored
    assert ref.size_recorded
    assert store.reads == 0


def test_metadata_is_a_copy(store: MemoryBackend) -> None:
    stored = _insert(Video(pattern(4, 16, 16), fps=30))
    ref = _fetch(stored)
    copied = ref.metadata
    assert copied == stored
    copied["shape"].append(1)
    copied["rate"] = "60"
    assert ref.shape == (4, 16, 16, 3)
    assert ref.rate == 30
    assert ref.metadata == stored
    with pytest.raises(AttributeError):
        ref.metadata = {}  # type: ignore[misc]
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
    assert ref.rate == 30
    assert (ref.gop, ref.crf) == (30, 18)
    # the keys it lacks stay absent from the copy; size is not recorded
    assert ref.metadata == old
    assert ref.size_recorded is False
    assert Mp4Codec().referenced_paths(old) == [(PATH, None)]
    with pytest.raises(dj.DataJointError, match="without a poster"):
        ref.poster()
    # fps alone, as a number
    fps_only = Mp4Ref({**old, "rate": None, "fps": 29.97}, MemoryBackend())
    assert fps_only.fps == fps_only.rate == Fraction(2997, 100)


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
        (
            np.zeros((48, 64, 1, 5), np.uint8),
            0,
            r"\(height, width, 1, frames\),.*frame_axis=-1",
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
        "frames last one channel",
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


# The stored file


def test_stored_file(store: MemoryBackend) -> None:
    stored = _insert(Video(pattern(12, 32, 48), fps=30))
    data = store.files[PATH]
    ref = _fetch(stored)
    reads = store.reads
    assert ref.file_size == len(data)  # from the metadata
    assert (store.reads, store.sizes) == (reads, 0)
    assert ref.size == 12 * 32 * 48 * 3  # values, as for NpyRef
    assert ref.read_head(100) == data[:100]
    assert ref.read_head() == data[:65536]
    assert ref.read_head(10**9) == data
    assert ref.read_head(0) == b""
    with ref.open() as file:
        assert file.read() == data
        file.seek(8)
        assert file.read(4) == data[8:12]
    ref.check()


@pytest.mark.parametrize("n", [-1, 1.5, True, "8"])
def test_read_head_refuses(n: Any) -> None:
    ref = Mp4Ref({"path": PATH, "shape": [1, 2, 2], "dtype": "uint8"}, MemoryBackend())
    with pytest.raises(ValueError, match="number of bytes"):
        ref.read_head(n)


def test_file_size_of_earlier_metadata() -> None:
    """Without size in the metadata, the store is asked once."""
    data = encode_mp4(Video(pattern(4, 16, 16), fps=30))
    old = {"path": PATH, "store": None, "dtype": "uint8", "shape": [4, 16, 16, 3],
           "fps": 30.0, "rate": "30"}  # fmt: skip
    backend = MemoryBackend({PATH: data})
    ref = Mp4Ref(old, backend)
    assert not ref.size_recorded
    assert ref.file_size == len(data)
    assert ref.file_size == len(data)
    assert (backend.sizes, backend.reads) == (1, 0)
    # asking the store does not record the size in the metadata
    assert not ref.size_recorded
    assert "size" not in ref.metadata

    class NoSize:
        def get_buffer(self, path: str) -> bytes:
            return backend.files[path]

    plain = Mp4Ref(old, NoSize())
    assert plain.file_size == len(data)
    assert plain.read_head(10) == data[:10]
    with plain.open() as file:
        assert file.read() == data
    plain.check()


class _RangedStore(MemoryBackend):
    """A store with a file system that reads byte ranges, as DataJoint's has."""

    def __init__(self, files: dict[str, bytes]) -> None:
        super().__init__(files)
        self.ranges: list[tuple[int, int]] = []
        store = self

        class FileSystem:
            def cat_file(self, path: str, start: int, end: int) -> bytes:
                assert path.startswith("/root/")
                store.ranges.append((start, end))
                return store.files[path.removeprefix("/root/")][start:end]

        self.fs = FileSystem()

    def _full_path(self, path: str) -> str:
        return "/root/" + path

    def get_buffer(self, path: str) -> bytes:
        msg = f"downloaded the whole of {path}"
        raise AssertionError(msg)


def _padded(mp4: bytes, padding: int) -> bytes:
    """``mp4`` with a free box of ``padding`` bytes after ftyp (offsets not fixed)."""
    (ftyp,) = struct.unpack(">I", mp4[:4])
    free = struct.pack(">I4s", padding, b"free") + bytes(padding - 8)
    return mp4[:ftyp] + free + mp4[ftyp:]


def test_check_reads_ranges_until_moov() -> None:
    from dj_mp4_codecs import Mp4FormatError, Mp4IncompleteError  # noqa: PLC0415

    mp4 = encode_mp4(Video(pattern(30, 16, 16), fps=30))
    store = _RangedStore({PATH: mp4, "padded.mp4": _padded(mp4, 200_000)})
    ref = Mp4Ref({"path": PATH, "shape": [30, 16, 16, 3], "dtype": "uint8"}, store)
    ref.check()
    # the codec's moov is in the first 64 KiB; no read asks past the end
    assert store.ranges == [(0, len(mp4))]
    assert ref.read_head(10) == mp4[:10]

    store.ranges.clear()
    padded = Mp4Ref({"path": "padded.mp4", "shape": [30, 16, 16, 3],
                     "dtype": "uint8"}, store)  # fmt: skip
    padded.check()
    starts, ends = zip(*store.ranges, strict=True)
    assert set(starts) == {0}
    assert len(ends) == 3  # 64 KiB; up to the moov header; up to the end of moov
    assert ends[0] == 65536
    assert ends[1] >= 200_000

    # broken and truncated files
    broken = Mp4Ref({"path": "b.mp4", "shape": [1, 2, 2], "dtype": "uint8"},
                    MemoryBackend({"b.mp4": b"\x00" * 64}))  # fmt: skip
    with pytest.raises(Mp4FormatError, match="file type first"):
        broken.check()
    cut = Mp4Ref({"path": "c.mp4", "shape": [1, 2, 2], "dtype": "uint8"},
                 MemoryBackend({"c.mp4": mp4[:200]}))  # fmt: skip
    with pytest.raises(Mp4IncompleteError):
        cut.check()


def test_check_reads_no_more_than_the_file() -> None:
    """Boxes that claim to run past the end of the file are not read for."""
    from dj_mp4_codecs import Mp4IncompleteError  # noqa: PLC0415

    ftyp = struct.pack(">I4s4sI4s", 20, b"ftyp", b"isom", 0, b"avc1")
    huge_moov = struct.pack(">I4sQ", 1, b"moov", 1 << 62) + bytes(100_000)
    padding = struct.pack(">I4s", 1024, b"free") + bytes(1016)
    huge, padded = ftyp + huge_moov, ftyp + padding * 4096
    store = _RangedStore({"huge.mp4": huge, "padded.mp4": padded})
    ref = Mp4Ref({"path": "huge.mp4", "shape": [1, 2, 2], "dtype": "uint8"}, store)
    with pytest.raises(Mp4IncompleteError, match=f"ends at {len(huge)} bytes"):
        ref.check()
    assert store.ranges == [(0, 65536)]

    store.ranges.clear()
    ref = Mp4Ref({"path": "padded.mp4", "shape": [1, 2, 2], "dtype": "uint8"}, store)
    with pytest.raises(Mp4IncompleteError):
        ref.check()
    assert max(end for _, end in store.ranges) <= len(padded)
    assert ref.read_head(1 << 62) == padded
    assert store.ranges[-1] == (0, len(padded))


def test_missing_file_raises_missing_external_file() -> None:
    from datajoint.errors import MissingExternalFile  # noqa: PLC0415

    class Gone(MemoryBackend):
        def open(self, path: str, mode: str) -> io.BytesIO:
            del mode
            raise FileNotFoundError(path)

        def size(self, path: str) -> int:
            raise FileNotFoundError(path)

    old = {"path": PATH, "shape": [1, 2, 2], "dtype": "uint8", "rate": "30"}
    ref = Mp4Ref(old, Gone())
    for read in (
        lambda: ref.file_size,
        ref.open,
        ref.read_head,
        ref.check,
        lambda: ref[0],
    ):
        with pytest.raises(MissingExternalFile, match=PATH):
            read()


def test_check_gives_up_after_bounded_reads() -> None:
    from dj_mp4_codecs import Mp4IncompleteError, _format  # noqa: PLC0415

    reads: list[int] = []

    def endless(length: int) -> bytes:
        """A file of padding boxes that never reaches moov."""
        reads.append(length)
        box = struct.pack(">I4s", 4096, b"free") + bytes(4088)
        ftyp = struct.pack(">I4s4sI4s", 20, b"ftyp", b"isom", 0, b"avc1")
        return (ftyp + box * (length // 4096 + 1))[:length]

    with pytest.raises(Mp4IncompleteError, match="no complete moov box"):
        _format._check_leading(endless)
    assert len(reads) == _format._MAX_READS
