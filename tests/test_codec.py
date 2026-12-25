"""The codec through DataJoint, with a database and a store: a local folder or S3."""

from __future__ import annotations

import struct
from fractions import Fraction

import datajoint as dj
import numpy as np
import pytest
from datajoint.errors import MissingExternalFile

from dj_mp4_codecs import Mp4IncompleteError, Mp4Ref, Video, VideoFile, check_mp4

from .media import b_frames, decode_all, movie, packets, unchecked

FRAMES, HEIGHT, WIDTH = 24, 32, 48
# each frame a flat gray level that identifies it
NUMBERED = np.repeat(
    np.arange(0, FRAMES * 10, 10, dtype=np.uint8), HEIGHT * WIDTH
).reshape(FRAMES, HEIGHT, WIDTH)


def _levels(frames: np.ndarray) -> list[int]:
    means = frames.reshape(len(frames), -1).mean(axis=1)
    levels: list[int] = np.rint(means / 10).astype(int).tolist()
    return levels


def _table(schema: dj.Schema) -> type[dj.Manual]:
    @schema
    class Recording(dj.Manual):  # type: ignore[misc]
        definition = """
        id : int32
        ---
        movie : <mp4@store>
        """

    return Recording


def test_gray_roundtrip(schema: dj.Schema) -> None:
    recording = _table(schema)
    recording.insert1(
        {"id": 1, "movie": Video(NUMBERED, fps=Fraction(30000, 1001), gop=6)}
    )
    ref = (recording & {"id": 1}).fetch1("movie")
    assert isinstance(ref, Mp4Ref)
    assert ref.shape == NUMBERED.shape
    assert ref.dtype == np.dtype(np.uint8)
    assert ref.fps == Fraction(30000, 1001)
    assert ref.gop == 6
    assert ref.path.endswith(".mp4")
    assert _levels(ref[13:17]) == [13, 14, 15, 16]
    assert _levels(np.asarray(ref)) == list(range(FRAMES))


def test_rgb_roundtrip(schema: dj.Schema) -> None:
    recording = _table(schema)
    rgb = np.stack([NUMBERED, NUMBERED, NUMBERED], axis=-1)
    rgb[..., 2] = 200
    recording.insert1({"id": 1, "movie": Video(rgb, fps=24)})
    ref = (recording & {"id": 1}).fetch1("movie")
    assert ref.shape == rgb.shape
    frame = ref[5]
    assert frame.shape == (HEIGHT, WIDTH, 3)
    assert np.abs(frame.astype(int) - rgb[5]).max() <= 3
    loaded = ref.load()
    # exactly 1.5 with the FFmpeg builds of PyAV 15 to 17
    assert np.abs(loaded.astype(int) - rgb).mean() <= 1.5


def test_stored_metadata(schema: dj.Schema) -> None:
    recording = _table(schema)
    recording.insert1({"id": 1, "movie": Video(NUMBERED, fps=29.97, crf=23)})
    ref = (recording & {"id": 1}).fetch1("movie")
    meta = ref._meta
    assert meta["fps"] == pytest.approx(29.97)
    assert meta["rate"] == "2997/100"
    assert meta["codec"] == "h264"
    assert meta["profile"] == "high"
    assert meta["pix_fmt"] == "yuv420p"
    assert meta["gop"] == 30
    assert meta["crf"] == 23
    assert meta["shape"] == list(NUMBERED.shape)
    assert meta["dtype"] == "uint8"


@pytest.mark.parametrize(
    "value",
    [
        NUMBERED,
        unchecked(Video, NUMBERED[:, :31], fps=30),
        unchecked(Video, NUMBERED, fps=0),
    ],
    ids=["bare array", "odd height", "fps 0"],
)
def test_insert_refuses(schema: dj.Schema, value: object) -> None:
    recording = _table(schema)
    with pytest.raises(dj.DataJointError, match="<mp4>"):
        recording.insert1({"id": 1, "movie": value})
    assert len(recording()) == 0


def test_remux_roundtrip(schema: dj.Schema) -> None:
    recording = _table(schema)
    source = movie(60, gop=25, bframes=3, rate=Fraction(30000, 1001))
    assert b_frames(source) > 0
    recording.insert1({"id": 1, "movie": VideoFile(source)})
    ref = (recording & {"id": 1}).fetch1("movie")
    assert ref.provenance == "remux"
    assert ref.lossless
    assert ref.fps == Fraction(30000, 1001)
    full = decode_all(source)
    np.testing.assert_array_equal(ref[20:30], full[20:30])
    np.testing.assert_array_equal(ref.load(), full)
    stored = ref._backend.get_buffer(ref.path)
    check_mp4(stored)
    assert packets(stored) == packets(source)


def test_stored_file(schema: dj.Schema) -> None:
    """The stored file through the store's own backend: a local folder or S3."""
    recording = _table(schema)
    recording.insert1({"id": 1, "movie": Video(NUMBERED, fps=30, gop=6)})
    ref = (recording & {"id": 1}).fetch1("movie")
    data = ref._backend.get_buffer(ref.path)
    assert ref.file_size == len(data) == ref._backend.size(ref.path)
    assert ref.read_head(1000) == data[:1000]
    assert ref.read_head(len(data) + 10) == data
    with ref.open() as file:
        file.seek(len(data) - 16)
        assert file.read() == data[-16:]
    ref.check()
    # metadata written before size was recorded
    old = dict(ref._meta)
    del old["size"]
    assert Mp4Ref(old, ref._backend).file_size == len(data)
    np.testing.assert_array_equal(ref.compare(NUMBERED).peak <= 3, True)


def test_broken_and_missing_stored_files(schema: dj.Schema) -> None:
    """Through the store's own backend: a local folder or S3."""
    recording = _table(schema)
    recording.insert1({"id": 1, "movie": Video(NUMBERED, fps=30)})
    ref = (recording & {"id": 1}).fetch1("movie")
    backend = ref._backend
    old = dict(ref._meta)
    del old["size"]  # as earlier versions wrote it; the store gives the size
    # a moov box that claims 2**62 bytes: refused without reading for them
    ftyp = struct.pack(">I4s4sI4s", 20, b"ftyp", b"isom", 0, b"avc1")
    broken = ref.path.removesuffix(".mp4") + "_broken.mp4"
    moov = struct.pack(">I4sQ", 1, b"moov", 1 << 62) + bytes(100_000)
    backend.put_buffer(ftyp + moov, broken)
    with pytest.raises(Mp4IncompleteError, match="ends at 100036 bytes"):
        Mp4Ref(old | {"path": broken}, backend).check()
    backend.remove(broken)
    backend.remove(ref.path)
    gone = Mp4Ref(old, backend)
    for read in (
        lambda: gone.file_size,
        gone.open,
        gone.read_head,
        gone.check,
        lambda: gone[0],
    ):
        with pytest.raises(MissingExternalFile):
            read()


def test_poster_is_collected_with_the_movie(schema: dj.Schema) -> None:
    recording = _table(schema)
    recording.insert1({"id": 1, "movie": Video(NUMBERED, fps=30, poster=5)})
    recording.insert1({"id": 2, "movie": Video(NUMBERED, fps=30)})
    ref = (recording & {"id": 1}).fetch1("movie")
    assert ref.poster_path == ref.path.removesuffix(".mp4") + ".png"
    assert _levels(ref.poster()[None]) == [5]
    backend = ref._backend
    assert backend.exists(ref.path)
    assert backend.exists(ref.poster_path)

    collector = dj.gc.GarbageCollector(schema, store="store")
    report = collector.collect(dry_run=True)
    assert report["scan_errors"] == []
    assert report["schema_paths_stored"] == 3
    assert report["orphaned_schema_paths"] == []  # the poster counts as referenced

    (recording & {"id": 1}).delete()
    report = collector.collect(dry_run=False)
    assert sorted(report["orphaned_schema_paths"]) == sorted(
        [ref.path, ref.poster_path]
    )
    assert report["schema_paths_deleted"] == 2
    assert not backend.exists(ref.path)
    assert not backend.exists(ref.poster_path)
    # the other row's movie is untouched
    other = (recording & {"id": 2}).fetch1("movie")
    assert _levels(other[3:5]) == [3, 4]
