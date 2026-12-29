"""The MP4 files the codec writes, and the reference that reads them, without a database."""

from __future__ import annotations

import io
import struct
from decimal import Decimal
from fractions import Fraction
from typing import Any

import av
import datajoint as dj
import numpy as np
import numpy.typing as npt
import pytest

from dj_mp4_codecs import Mp4Codec, Mp4Ref, Video, encode_mp4, read_frames

from .media import packets as packets_of
from .media import unchecked

FRAMES, HEIGHT, WIDTH = 40, 32, 48


def _moving(gray: bool = False) -> npt.NDArray[np.uint8]:
    """A smooth wave that moves a little each frame, so every frame differs."""
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    t = np.arange(FRAMES)[:, None, None]
    phase = (x[None] / WIDTH + y[None] / HEIGHT) * np.pi + t / 10
    base = 128 + 100 * np.sin(phase)
    if not gray:
        channels = [base, 128 + 100 * np.cos(phase), 128 + 60 * np.sin(2 * phase)]
        base = np.stack(channels, axis=-1)
    frames: npt.NDArray[np.uint8] = np.rint(base).astype(np.uint8)
    return frames


RGB = _moving()
GRAY = _moving(gray=True)
# a frame number drawn as a flat level, so each decoded frame can be identified
NUMBERED = np.repeat(
    np.arange(0, FRAMES * 6, 6, dtype=np.uint8), HEIGHT * WIDTH
).reshape(FRAMES, HEIGHT, WIDTH)


# A minimal ISO base media file (MP4) box reader

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf"}


def _boxes(
    data: bytes, start: int = 0, end: int | None = None
) -> list[tuple[bytes, bytes]]:
    """The (type, body) of each box in data[start:end]."""
    end = len(data) if end is None else end
    out = []
    pos = start
    while pos < end:
        size, kind = struct.unpack(">I4s", data[pos : pos + 8])
        header = 8
        if size == 1:
            (size,) = struct.unpack(">Q", data[pos + 8 : pos + 16])
            header = 16
        elif size == 0:
            size = end - pos
        out.append((kind, data[pos + header : pos + size]))
        pos += size
    assert pos == end
    return out


def _tree(data: bytes) -> dict[bytes, list[Any]]:
    """Boxes by type; container boxes hold their children the same way."""
    tree: dict[bytes, list[Any]] = {}
    for kind, body in _boxes(data):
        tree.setdefault(kind, []).append(_tree(body) if kind in CONTAINERS else body)
    return tree


def _stbl(mp4: bytes) -> dict[bytes, list[Any]]:
    (moov,) = _tree(mp4)[b"moov"]
    (trak,) = moov[b"trak"]
    (mdia,) = trak[b"mdia"]
    (minf,) = mdia[b"minf"]
    (stbl,) = minf[b"stbl"]
    return stbl  # type: ignore[no-any-return]


def _table(body: bytes, fields: int) -> list[tuple[int, ...]]:
    """Entries of a full box that holds a count and then `fields` 32-bit ints per entry."""
    (count,) = struct.unpack(">I", body[4:8])
    flat = struct.unpack(f">{count * fields}I", body[8 : 8 + 4 * count * fields])
    return [flat[i : i + fields] for i in range(0, len(flat), fields)]


# The output format, from the file's bytes


def test_ftyp_first_and_moov_before_mdat() -> None:
    mp4 = encode_mp4(Video(RGB, fps=30))
    kinds = [kind for kind, _ in _boxes(mp4)]
    assert kinds[0] == b"ftyp"
    assert kinds.count(b"moov") == 1
    assert kinds.count(b"mdat") == 1
    assert kinds.index(b"moov") < kinds.index(b"mdat")
    ftyp = _boxes(mp4)[0][1]
    brands = {ftyp[i : i + 4] for i in range(8, len(ftyp), 4)}
    assert ftyp[:4] == b"isom"
    assert b"avc1" in brands


def test_edit_list_starts_at_zero() -> None:
    (moov,) = _tree(encode_mp4(Video(RGB, fps=30)))[b"moov"]
    (trak,) = moov[b"trak"]
    for edts in trak.get(b"edts", []):
        for elst in edts.get(b"elst", []):
            version = elst[0]
            count, entries = struct.unpack(">I", elst[4:8])[0], elst[8:]
            size = 20 if version == 1 else 12
            for i in range(count):
                entry = entries[i * size : (i + 1) * size]
                media_time = (
                    struct.unpack(">q", entry[8:16])[0]
                    if version == 1
                    else struct.unpack(">i", entry[4:8])[0]
                )
                assert media_time == 0


def test_one_video_track_no_audio() -> None:
    (moov,) = _tree(encode_mp4(Video(RGB, fps=30)))[b"moov"]
    (trak,) = moov[b"trak"]
    (mdia,) = trak[b"mdia"]
    (hdlr,) = mdia[b"hdlr"]
    assert hdlr[8:12] == b"vide"
    tkhd = trak[b"tkhd"][0]
    # track width and height are 16.16 fixed point at the end of tkhd
    assert struct.unpack(">II", tkhd[-8:]) == (WIDTH << 16, HEIGHT << 16)
    assert b"soun" not in encode_mp4(Video(RGB, fps=30)).split(b"mdat")[0]


@pytest.mark.parametrize(("frames", "profile"), [(RGB, 100), (GRAY, 100)])
def test_avc1_sample_entry(frames: np.ndarray, profile: int) -> None:
    stsd = _stbl(encode_mp4(Video(frames, fps=30)))[b"stsd"][0]
    (count,) = struct.unpack(">I", stsd[4:8])
    assert count == 1
    (kind, entry), *_ = _boxes(stsd, 8)
    assert kind == b"avc1"
    width, height = struct.unpack(">HH", entry[24:28])
    assert (width, height) == (WIDTH, HEIGHT)
    # the visual sample entry is 78 bytes; its child boxes follow
    children = dict(_boxes(entry, 78))
    avcc = children[b"avcC"]
    assert avcc[0] == 1  # configurationVersion
    assert avcc[1] == profile  # AVCProfileIndication: 100 is High


def test_constant_frame_rate_and_keyframes() -> None:
    gop = 8
    stbl = _stbl(encode_mp4(Video(RGB, fps=Fraction(30000, 1001), gop=gop)))
    # one (count, duration) entry: every frame lasts the same time
    ((count, duration),) = _table(stbl[b"stts"][0], 2)
    assert count == FRAMES
    assert duration > 0
    # sync samples, numbered from 1, exactly every `gop` frames
    keyframes = [n for (n,) in _table(stbl[b"stss"][0], 1)]
    assert keyframes == list(range(1, FRAMES + 1, gop))
    # no composition offsets: no B-frames, decode order is display order
    assert b"ctts" not in stbl


@pytest.mark.parametrize(
    ("fps", "rate"),
    [
        (30, Fraction(30)),
        (29.97, Fraction(2997, 100)),
        (Fraction(30000, 1001), Fraction(30000, 1001)),
        (0.5, Fraction(1, 2)),
    ],
)
def test_frame_rate(fps: float | Fraction, rate: Fraction) -> None:
    mp4 = encode_mp4(Video(RGB[:4], fps=fps))
    with av.open(io.BytesIO(mp4)) as container:
        stream = container.streams.video[0]
        assert stream.average_rate == rate
        assert stream.frames == 4


@pytest.mark.parametrize("frames", [RGB, GRAY], ids=["rgb", "gray"])
def test_pixel_format_and_profile(frames: np.ndarray) -> None:
    with av.open(io.BytesIO(encode_mp4(Video(frames, fps=30)))) as container:
        assert len(container.streams) == 1
        assert not container.streams.audio
        (stream,) = container.streams.video
        context = stream.codec_context
        assert context.name == "h264"
        assert context.profile == "High"
        assert context.pix_fmt == "yuv420p"
        assert (context.width, context.height) == (WIDTH, HEIGHT)


# Decoding


@pytest.mark.parametrize("frames", [RGB, GRAY], ids=["rgb", "gray"])
def test_roundtrip_is_close(frames: np.ndarray) -> None:
    decoded = read_frames(
        encode_mp4(Video(frames, fps=30)), 0, FRAMES, fps=30, gray=frames.ndim == 3
    )
    assert decoded.dtype == np.uint8
    assert decoded.shape == frames.shape
    # lossy (4:2:0 chroma, H.264), but close for smooth content at the default quality
    error = np.abs(decoded.astype(int) - frames)
    assert error.mean() < 5


@pytest.mark.parametrize(
    ("start", "stop"), [(0, 1), (7, 9), (8, 9), (17, 30), (39, 40)]
)
def test_read_range(start: int, stop: int) -> None:
    mp4 = encode_mp4(Video(NUMBERED, fps=25, gop=8))
    frames = read_frames(mp4, start, stop, fps=25, gray=True)
    levels = np.rint(frames.mean(axis=(1, 2)) / 6).astype(int)
    assert levels.tolist() == list(range(start, stop))


def test_read_past_end() -> None:
    mp4 = encode_mp4(Video(NUMBERED[:4], fps=25))
    with pytest.raises(
        dj.DataJointError,
        match=r"decoded 2 frames, expected 4 \(frames 2\.\.5\); .* may be truncated",
    ):
        read_frames(mp4, 2, 6, fps=25, gray=True)


# Validation


@pytest.mark.parametrize(
    "value",
    [np.zeros((2, 4, 4), np.uint8), [[0, 1], [1, 0]]],
    ids=["bare array", "list"],
)
def test_refuses_other_values(value: object) -> None:
    with pytest.raises(dj.DataJointError, match="<mp4>"):
        Mp4Codec().validate(value)
    with pytest.raises(dj.DataJointError, match="<mp4>"):
        encode_mp4(value)  # type: ignore[arg-type]


ZEROS = np.zeros((2, 4, 4), np.uint8)


@pytest.mark.parametrize(
    "fields",
    [
        {"frames": [[0]]},
        {"frames": np.zeros((2, 4, 4), np.float32)},
        {"frames": np.zeros((2, 4, 4), np.uint16)},
        {"frames": np.zeros((2, 4, 4, 4), np.uint8)},
        {"frames": np.zeros((2, 4, 4, 2), np.uint8)},
        {"frames": np.zeros((4, 4), np.uint8)},
        {"frames": np.zeros((0, 4, 4), np.uint8)},
        {"frames": np.zeros((2, 5, 4), np.uint8)},
        {"frames": np.zeros((2, 4, 7, 3), np.uint8)},
        {"frames": np.zeros((2, 4, 6, 1), np.uint8), "frame_axis": -1},
        {"fps": 0},
        {"fps": -30},
        {"fps": float("nan")},
        {"fps": float("inf")},
        {"fps": 1001},
        {"fps": None},
        {"fps": "30"},
        {"fps": True},
        {"fps": 0.0001},
        {"fps": Decimal("NaN")},
        {"fps": Decimal("sNaN")},
        {"fps": Decimal("Infinity")},
        {"fps": Decimal("0.0001")},
        {"fps": Decimal(1001)},
        {"fps": Decimal("1E+5000")},
        {"fps": Decimal("1E-5000")},
        {"fps": Decimal("1E+99999999")},
        {"fps": 30, "crf": 52},
        {"fps": 30, "crf": 0},
        {"fps": Fraction(1, 1002)},
        {"fps": 30, "gop": 0},
        {"fps": 30, "gop": 2.5},
        {"fps": 30, "poster": 2},
        {"fps": 30, "poster": "first"},
        {"fps": 30, "frame_axis": 1},
    ],
    ids=[
        "frames not an array",
        "float",
        "uint16",
        "4 channels",
        "2 channels",
        "single image",
        "no frames",
        "odd height",
        "odd width",
        "1 channel with frames last read as frames first",
        "fps 0",
        "negative fps",
        "fps nan",
        "fps inf",
        "fps too high",
        "fps missing",
        "fps string",
        "fps bool",
        "fps too low",
        "fps decimal nan",
        "fps decimal snan",
        "fps decimal inf",
        "fps decimal too low",
        "fps decimal too high",
        "fps decimal huge exponent",
        "fps decimal tiny exponent",
        "fps decimal vast exponent",
        "crf",
        "crf 0 (lossless)",
        "fps below 1/1001",
        "gop 0",
        "gop float",
        "poster out of range",
        "poster string",
        "frame axis 1",
    ],
)
def test_refuses(fields: dict[str, Any]) -> None:
    """Refused when the Video is made, and by the codec, with the same message."""
    defaults: dict[str, Any] = {"frames": ZEROS, "fps": 30}
    fields = defaults | fields
    with pytest.raises(dj.DataJointError, match="<mp4>") as made:
        Video(**fields)
    value = unchecked(Video, **fields)
    with pytest.raises(dj.DataJointError, match="<mp4>") as validated:
        Mp4Codec().validate(value)
    assert str(validated.value) == str(made.value)
    with pytest.raises(dj.DataJointError, match="<mp4>"):
        encode_mp4(value)


def test_refuses_a_video_changed_after_it_was_made() -> None:
    """The codec checks again on insert: an array can change shape in place."""
    frames = np.zeros((2, 4, 4), np.uint8)
    value = Video(frames, fps=30)
    # resize changes the array itself, as the Video holds it; assigning to
    # .shape would too, but NumPy 2.5 deprecates that
    frames.resize((2, 2, 8), refcheck=False)
    Mp4Codec().validate(value)
    frames.resize((4, 8), refcheck=False)  # one image, no frame axis
    with pytest.raises(dj.DataJointError, match="frames of shape"):
        Mp4Codec().validate(value)
    with pytest.raises(dj.DataJointError, match="frames of shape"):
        encode_mp4(value)


@pytest.mark.parametrize(
    ("fps", "rate"),
    [
        (Decimal("29.970"), Fraction(2997, 100)),
        (Decimal("29.97"), Fraction(2997, 100)),
        (Decimal("23.976"), Fraction(2997, 125)),
        (Decimal(30), Fraction(30)),
        (Decimal("0.5"), Fraction(1, 2)),
        (Decimal("29.97002997002997"), Fraction(30000, 1001)),
        (1 / 1001, Fraction(1, 1001)),  # the lowest rate, as a float
    ],
)
def test_decimal_fps_is_exact(fps: Decimal, rate: Fraction) -> None:
    from dj_mp4_codecs._values import _frame_rate  # noqa: PLC0415

    assert _frame_rate(fps) == rate
    mp4 = encode_mp4(Video(GRAY[:3], fps=fps))
    with av.open(io.BytesIO(mp4)) as container:
        assert container.streams.video[0].average_rate == rate


def test_fps_message_names_the_value_given() -> None:
    with pytest.raises(dj.DataJointError, match=r"got Decimal\('-30'\)"):
        Video(GRAY[:3], fps=Decimal(-30))
    with pytest.raises(dj.DataJointError, match=r"got Decimal\('1E\+5000'\)"):
        Video(GRAY[:3], fps=Decimal("1E+5000"))


def test_decimal_fps_too_finely_divided() -> None:
    with pytest.raises(dj.DataJointError, match="denominator of at most 1001"):
        Video(GRAY[:3], fps=Decimal("0.0011"))


@pytest.mark.parametrize("frame_axis", [0, -1])
def test_one_channel_is_gray(frame_axis: int) -> None:
    frames = GRAY[:6, :, :, None]  # (t, h, w, 1)
    if frame_axis == -1:
        frames = np.moveaxis(frames, 0, -1)  # (h, w, 1, t)
    mp4 = encode_mp4(Video(frames, fps=25, frame_axis=frame_axis))
    assert packets_of(mp4) == packets_of(encode_mp4(Video(GRAY[:6], fps=25)))


def test_encoder_errors_are_wrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    from dj_mp4_codecs import _write  # noqa: PLC0415

    def fail(*_: object, **__: object) -> int:
        raise av.error.FFmpegError(22, "refused by libx264")

    monkeypatch.setattr(_write, "_encode_frames", fail)
    with pytest.raises(dj.DataJointError, match="<mp4> encoding failed"):
        encode_mp4(Video(RGB, fps=30))


def test_refusal_messages() -> None:
    with pytest.raises(dj.DataJointError, match=r"Video\(frames, fps=\.\.\.\)"):
        Mp4Codec().validate(RGB)
    with pytest.raises(
        dj.DataJointError, match=r"even height and width, got 5 x 4.*Crop"
    ):
        Mp4Codec().validate(Video(np.zeros((2, 5, 4), np.uint8), fps=30))


def test_smallest_video() -> None:
    frame = np.full((1, 2, 2, 3), 200, np.uint8)
    decoded = read_frames(encode_mp4(Video(frame, fps=1)), 0, 1, fps=1, gray=False)
    assert decoded.shape == (1, 2, 2, 3)


# The lazy reference


class _Files:
    """A storage backend holding files in memory, for loading an Mp4Ref without a store."""

    def __init__(self, files: dict[str, bytes], *, seekable: bool = True) -> None:
        self.files = files
        self.reads = 0
        if not seekable:
            self.open = None  # type: ignore[assignment,method-assign]

    def get_buffer(self, path: str) -> bytes:
        self.reads += 1
        return self.files[path]

    def open(self, path: str, mode: str) -> io.BytesIO:  # pylint: disable=method-hidden
        assert mode == "rb"
        self.reads += 1
        return io.BytesIO(self.files[path])


def _ref(
    frames: np.ndarray, *, seekable: bool = True, gop: int = 8
) -> tuple[Mp4Ref, _Files]:
    backend = _Files(
        {"x/movie.mp4": encode_mp4(Video(frames, fps=25, gop=gop))}, seekable=seekable
    )
    meta = {
        "path": "x/movie.mp4",
        "store": None,
        "dtype": "uint8",
        "shape": list(frames.shape),
        "fps": 25.0,
        "rate": "25",
        "gop": gop,
    }
    return Mp4Ref(meta, backend), backend


def test_ref_metadata_without_io() -> None:
    ref, backend = _ref(RGB)
    assert ref.shape == RGB.shape
    assert ref.dtype == np.dtype(np.uint8)
    assert ref.fps == 25
    assert ref.gop == 8
    assert len(ref) == FRAMES
    assert repr(ref) == f"Mp4Ref(shape={RGB.shape}, fps=25, not loaded)"
    assert backend.reads == 0


@pytest.mark.parametrize("seekable", [True, False])
def test_ref_reads_frames(seekable: bool) -> None:
    ref, _ = _ref(NUMBERED, seekable=seekable)

    def levels(frames: np.ndarray) -> list[int]:
        means = frames.reshape(len(frames), -1).mean(axis=1)
        values: list[int] = np.rint(means / 6).astype(int).tolist()
        return values

    assert levels(ref[10:13]) == [10, 11, 12]
    assert levels(ref.frames(30)) == list(range(30, FRAMES))
    assert levels(ref[5:20:5]) == [5, 10, 15]
    assert levels(ref[-1][None]) == [FRAMES - 1]
    assert ref.frame(17).shape == (HEIGHT, WIDTH)
    assert ref[5:5].shape == (0, HEIGHT, WIDTH)
    assert not ref.is_loaded
    with pytest.raises(IndexError):
        ref.frame(FRAMES)


def test_ref_load_and_cache() -> None:
    ref, backend = _ref(RGB)
    loaded: npt.NDArray[np.uint8] = np.asarray(ref)
    assert loaded.shape == RGB.shape
    assert ref.is_loaded
    reads = backend.reads
    np.testing.assert_array_equal(ref[3:6], loaded[3:6])
    np.testing.assert_array_equal(ref[::-1], loaded[::-1])
    assert backend.reads == reads


def test_ref_refuses_mmap() -> None:
    ref, _ = _ref(RGB[:2])
    with pytest.raises(dj.DataJointError):
        ref.load(mmap_mode="r")


# The codec context, which DataJoint 2.3.4 and later pass

LEGACY_KEY = {
    "id": 1,
    "_schema": "s",
    "_table": "t",
    "_field": "f",
    "_config": dj.config,
}


@pytest.mark.parametrize(
    "context",
    [None, {"schema": "s", "table": "t", "field": "f"}],
    ids=["no context", "no config"],
)
def test_encode_needs_context(context: dict[str, Any] | None) -> None:
    with pytest.raises(dj.DataJointError, match=r"DataJoint 2\.3\.4"):
        Mp4Codec().encode(
            Video(RGB[:2], fps=30), key=LEGACY_KEY, context=context, store_name="store"
        )


def test_decode_needs_context() -> None:
    stored = {
        "path": "x.mp4",
        "store": None,
        "dtype": "uint8",
        "shape": [2, 2, 2],
        "rate": "30",
    }
    with pytest.raises(dj.DataJointError, match=r"missing: config"):
        Mp4Codec().decode(stored, key={"_config": dj.config}, context=None)
