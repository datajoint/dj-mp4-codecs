"""Per-frame quality of encoded videos, and the helpers that measure it."""

from __future__ import annotations

from fractions import Fraction

import datajoint as dj
import numpy as np
import numpy.typing as npt
import pytest

from dj_mp4_codecs import Mp4Ref, Quality, Video, VideoFile, encode_mp4, quality

from .media import MemoryBackend, decode_gray, frame_types, movie, pattern

GOP = 30


def _content(
    kind: str, height: int, width: int, count: int = 60
) -> npt.NDArray[np.uint8]:
    """Synthetic gray frames: uniform noise, a moving wave, or a wave with noise."""
    rng = np.random.default_rng(0)
    if kind == "noise":
        return rng.integers(0, 256, (count, height, width), dtype=np.uint8)
    y, x = np.mgrid[:height, :width]
    t = np.arange(count)[:, None, None]
    wave = 128 + 90 * np.sin((2 * x[None] / width + y[None] / height) * np.pi + t / 10)
    if kind == "smooth+noise":
        wave = wave + rng.normal(0, 6, wave.shape)
    frames: npt.NDArray[np.uint8] = np.clip(np.rint(wave), 0, 255).astype(np.uint8)
    return frames


# The encoder writes no B-frames


@pytest.mark.parametrize(
    "value",
    [
        Video(_content("noise", 126, 216, 40), fps=30),
        Video(_content("smooth+noise", 90, 160, 40), fps=Fraction(30000, 1001), gop=7),
        Video(pattern(40, 32, 48), fps=30, crf=30),
        VideoFile(movie(40, bframes=3), transcode=True),
    ],
    ids=["noise", "smooth+noise", "rgb", "transcoded b-frames"],
)
def test_encoded_frames_are_i_and_p(value: Video | VideoFile) -> None:
    gop = value.gop or GOP
    types = frame_types(encode_mp4(value))
    assert len(types) == 40
    assert types == ["I" if i % gop == 0 else "P" for i in range(40)]


# Quality from one frame to the next


@pytest.mark.parametrize("size", [(126, 216), (90, 160)], ids=["126x216", "90x160"])
@pytest.mark.parametrize(
    ("kind", "spread"),
    [("noise", 0.5), ("smooth", 2.5), ("smooth+noise", 2.0)],
)
def test_keyframes_get_no_quantizer_bonus(
    size: tuple[int, int], kind: str, spread: float
) -> None:
    """
    Keyframes get the quantizer of the other frames (ipratio=1).

    On these synthetic videos, with x264's default (ipratio=1.4) keyframes came
    out 2 to 4 dB better than the frames after them, which made up most of the
    per-frame spread. The bounds hold for this content only: on recorded
    videos, frame PSNR varies with the content too.
    """
    frames = _content(kind, *size)
    result = quality(frames, decode_gray(encode_mp4(Video(frames, fps=30))))
    keyframes = result.psnr[::GOP]
    others = np.delete(result.psnr, np.s_[::GOP])
    assert keyframes.mean() - others.mean() < 1.0
    assert result.psnr.max() - result.psnr.min() < spread


# quality() and Mp4Ref.compare()


def test_quality_of_known_errors() -> None:
    frames = np.full((3, 4, 6), 100, np.uint8)
    off = frames.copy()
    off[1] += 1  # every value 1 off: MSE 1
    off[2, 0, 0] = 0  # one value 100 off
    result = quality(frames, off)
    assert isinstance(result, Quality)
    assert result.psnr[0] == np.inf
    assert result.psnr[1] == pytest.approx(20 * np.log10(255))
    assert result.psnr[2] == pytest.approx(10 * np.log10(255**2 * 24 / 100**2))
    assert result.peak.tolist() == [0, 1, 100]
    summary = result.summary()
    assert summary["psnr_mean"] == np.inf
    assert summary["psnr_min"] == pytest.approx(result.psnr[2])
    assert (summary["peak_min"], summary["peak_max"]) == (0, 100)
    assert summary["peak_mean"] == pytest.approx(101 / 3)
    assert "3 frames" in repr(result)
    rgb = np.zeros((2, 4, 4, 3), np.uint8)
    assert quality(rgb, rgb + 2).peak.tolist() == [2, 2]


@pytest.mark.parametrize(
    ("a", "b", "message"),
    [
        (np.zeros((2, 4, 4), np.uint8), np.zeros((2, 4, 6), np.uint8), "shape"),
        (np.zeros((2, 4, 4), np.uint8), np.zeros((2, 4, 4), np.int16), "uint8"),
        (np.zeros((4, 4), np.uint8), np.zeros((4, 4), np.uint8), "uint8 frames"),
        (np.zeros((0, 4, 4), np.uint8), np.zeros((0, 4, 4), np.uint8), "uint8 frames"),
        (np.zeros((2, 4, 4, 5), np.uint8), np.zeros((2, 4, 4, 5), np.uint8), "3\\]"),
    ],
    ids=["shapes", "dtype", "one image", "empty", "5 channels"],
)
def test_quality_refuses(a: np.ndarray, b: np.ndarray, message: str) -> None:
    with pytest.raises(dj.DataJointError, match=message):
        quality(a, b)


@pytest.mark.parametrize("layout", ["frames first", "one channel", "frames last"])
def test_ref_compare(layout: str) -> None:
    frames = _content("smooth+noise", 32, 48, 12)
    mp4 = encode_mp4(Video(frames, fps=30, gop=6))
    meta = {"path": "m.mp4", "store": None, "dtype": "uint8",
            "shape": list(frames.shape), "rate": "30"}  # fmt: skip
    ref = Mp4Ref(meta, MemoryBackend({"m.mp4": mp4}))
    original, axis = frames, 0
    if layout == "one channel":
        original = frames[..., None]
    elif layout == "frames last":
        original, axis = np.moveaxis(frames, 0, -1), -1
    result = ref.compare(original, frame_axis=axis)
    expected = quality(frames, decode_gray(mp4))
    np.testing.assert_array_equal(result.psnr, expected.psnr)
    np.testing.assert_array_equal(result.peak, expected.peak)
    assert not ref.is_loaded
    with pytest.raises(dj.DataJointError, match="shape"):
        ref.compare(frames[:5])
    with pytest.raises(dj.DataJointError, match="frame_axis"):
        ref.compare(frames, frame_axis=1)
    with pytest.raises(dj.DataJointError, match=r"int16 of shape \(12, 32, 48, 1\)"):
        ref.compare(frames[..., None].astype(np.int16))
    with pytest.raises(dj.DataJointError, match="return_frames"):
        ref.compare(frames, return_frames=1)  # type: ignore[call-overload]


def test_ref_compare_returns_frames() -> None:
    """return_frames gives the frames compared, decoded once, not kept."""
    frames = _content("smooth+noise", 32, 48, 12)
    mp4 = encode_mp4(Video(frames, fps=30, gop=6))
    meta = {"path": "m.mp4", "store": None, "dtype": "uint8",
            "shape": list(frames.shape), "rate": "30"}  # fmt: skip
    store = MemoryBackend({"m.mp4": mp4})
    ref = Mp4Ref(meta, store)
    result, decoded = ref.compare(frames, return_frames=True)
    assert store.reads == 1
    assert not ref.is_loaded
    np.testing.assert_array_equal(decoded, decode_gray(mp4))
    expected = quality(frames, decoded)
    np.testing.assert_array_equal(result.psnr, expected.psnr)
    np.testing.assert_array_equal(result.peak, expected.peak)
    assert isinstance(ref.compare(frames, return_frames=False), Quality)
    assert store.reads == 2
    # after load(), compare decodes nothing more
    ref.load()
    _, again = ref.compare(frames, return_frames=True)
    assert store.reads == 3
    np.testing.assert_array_equal(again, decoded)
    # and returns the reference's own frames, as load() does, not a copy
    assert np.shares_memory(again, ref.load())
