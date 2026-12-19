"""The codec through DataJoint, with a database and a store: a local folder or S3."""

from __future__ import annotations

from fractions import Fraction

import datajoint as dj
import numpy as np
import pytest

from dj_mp4_codecs import Mp4Ref, Video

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
    assert np.abs(loaded.astype(int) - rgb).mean() < 1.5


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
    [NUMBERED, Video(NUMBERED[:, :31], fps=30), Video(NUMBERED, fps=0)],
    ids=["bare array", "odd height", "fps 0"],
)
def test_insert_refuses(schema: dj.Schema, value: object) -> None:
    recording = _table(schema)
    with pytest.raises(dj.DataJointError, match="<mp4>"):
        recording.insert1({"id": 1, "movie": value})
    assert len(recording()) == 0
