"""The values ``<mp4@>`` takes, and the checks that refuse the rest."""

from __future__ import annotations

import math
import os
from dataclasses import KW_ONLY, dataclass, field
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from datajoint import DataJointError

if TYPE_CHECKING:
    from types import ModuleType

    import numpy.typing as npt


MAX_FPS = 1000
"""The highest frame rate the codec writes, in frames per second."""

MIN_FPS = Fraction(1, 1001)
"""The lowest frame rate the codec writes: one frame every 1001 seconds."""

DEFAULT_GOP = 30
"""Frames from one keyframe to the next, unless ``Video.gop`` says otherwise."""

MAX_GOP = 600
DEFAULT_CRF = 18
"""x264 constant rate factor: 1 is the best quality, 51 the worst (0, lossless, needs a profile other than High); 18 looks lossless to most viewers."""

# Every encoded file carries these; the decoder and the tests rely on them.
CODEC = "h264"
PROFILE = "high"
PIX_FMT = "yuv420p"
# Pixel formats of H.264 streams that are stored as they are: 4:2:0, 8 bits.
# yuvj420p is the same layout, tagged full range.
_REMUX_PIX_FMTS = frozenset({"yuv420p", "yuvj420p"})
# x264 settings: a keyframe exactly every `gop` frames and no B-frames, so a frame's
# decode order is its display order and a read never starts more than `gop - 1`
# frames before the frame asked for. The color tags say what the conversion from
# RGB used (BT.601, limited range), so players convert back the same way.
# ipratio=1 gives keyframes the quantizer of the frames between them, instead of
# x264's default of a finer one (1.4), which removes the keyframes' quantizer
# bonus. Frame quality still varies with content, and at a given crf files are
# slightly smaller and slightly lower in mean PSNR: see "Quality" in the README.
_X264_PARAMS = (
    "scenecut=0:bframes=0:ipratio=1.0:colorprim=smpte170m:transfer=smpte170m:"
    "colormatrix=smpte170m:range=tv"
)
_INSTALL = "pip install 'dj-mp4-codecs[av]'"

ENCODE, REMUX, TRANSCODE = "encode", "remux", "transcode"


def _av() -> ModuleType:
    """Import PyAV, or say how to install it."""
    try:
        import av  # noqa: PLC0415
    except ImportError as error:
        msg = (
            "<mp4> needs PyAV (the `av` package) to encode, remux, and decode "
            f"videos; install it with `{_INSTALL}`. Metadata (shape, fps) of "
            "stored videos is available without it."
        )
        raise ImportError(msg) from error
    return av


@dataclass(frozen=True)
class Video:
    """
    Frames and the frame rate to play them at: the value ``<mp4@>`` encodes.

    An array alone does not say how fast to play it, so the codec takes the
    frames together with ``fps`` and refuses a bare array.

    Parameters
    ----------
    frames : numpy.ndarray
        ``uint8`` array of shape (frames, height, width) for grayscale video, or
        (frames, height, width, 3) for RGB. Height and width must be even. With
        ``frame_axis=-1``, (height, width, frames) or (height, width, 3, frames).
        A channel axis of length 1, as in (frames, height, width, 1) or
        (height, width, 1, frames), is grayscale: it is dropped, and the video
        is stored and fetched as (frames, height, width).
    fps : int, float, decimal.Decimal, or fractions.Fraction
        Frames per second, from 1/1001 to 1000. Any rate in that range is
        accepted, however slow; check the units if it is below 1. Use
        ``Fraction(30000, 1001)`` for NTSC rates. A ``Decimal`` is read
        exactly, like a ``Fraction``: ``Decimal("29.97")`` is 2997/100. Any
        rate, and a float, is then taken as the nearest fraction with a
        denominator of at most 1001, which must match it to within one part in
        a million.
    crf : int
        x264 constant rate factor, 1 to 51; lower is better quality and larger files.
    gop : int
        Frames from one keyframe to the next, 1 to 600. A read of frame ``i``
        decodes at most ``gop`` frames, from the keyframe at or before ``i``.
    poster : bool or int, optional
        Also store one frame as a PNG image next to the movie: ``True`` for the
        first frame, or the index of the frame (negative counts from the end).
    frame_axis : int
        The axis of ``frames`` that counts frames: ``0`` (the default) or ``-1``.

    Raises
    ------
    DataJointError
        At construction, for any value the codec refuses: the same checks, and
        messages, as :meth:`Mp4Codec.validate`, which runs them again on insert.
    """

    frames: npt.NDArray[np.uint8]
    fps: float | Fraction | Decimal
    crf: int = DEFAULT_CRF
    gop: int = DEFAULT_GOP
    poster: bool | int | None = field(default=None, kw_only=True)
    frame_axis: int = field(default=0, kw_only=True)

    def __post_init__(self) -> None:
        _check_video(self)


@dataclass(frozen=True)
class VideoFile:
    """
    An H.264 MP4 or MOV file to store as it is: the value ``<mp4@>`` remuxes.

    The coded frames are copied into the codec's file format without decoding
    or re-encoding them, so the stored video decodes to exactly the frames the
    source decodes to. The source must hold one H.264 video stream, 4:2:0 with
    8 bits per sample (``yuv420p`` or ``yuvj420p``), with an even height and
    width that do not change partway, and a constant frame rate; anything
    else is refused unless ``transcode=True``. An attached picture (cover art)
    is not counted as a video stream; it is dropped with ``drop_streams``.

    Parameters
    ----------
    source : str, os.PathLike, or bytes
        The path of the file, or its contents.
    fps : int, float, decimal.Decimal, or fractions.Fraction, optional
        The frame rate, read as for :class:`Video`. By default it is read exactly from the source's
        timestamps, which must then be evenly spaced, or rounded to the
        container's time base from an integer or NTSC rate (such as 30000/1001
        in milliseconds), each less than one tick from its place. When given,
        the frames are kept in display order and retimed to this rate; the
        coded frames are unchanged, and the stored metadata says ``retimed``
        if the rate is not the source's.
    transcode : bool
        Decode the source and re-encode its frames with the codec's own
        settings (``crf``, ``gop``, as for :class:`Video`) instead of copying
        them. Accepts any video format FFmpeg reads. The stored frames are
        then close to, not equal to, the source's.
    drop_streams : bool
        Store the video stream alone when the source also holds audio, data,
        or subtitle streams, or an attached picture, which are otherwise
        refused.
    crf, gop : int, optional
        Encoder settings, only with ``transcode=True``; the defaults are those
        of :class:`Video`.
    poster : bool or int, optional
        As for :class:`Video`. An index out of range is refused once the
        source's frames are counted, before it is remuxed or transcoded.

    Raises
    ------
    DataJointError
        At construction, for arguments of the wrong type or out of range, or a
        path that is not a file: the checks :meth:`Mp4Codec.validate` runs
        again on insert. The file's contents are read only on insert, which
        needs PyAV; that is when a source that cannot be stored is refused.
    """

    source: str | os.PathLike[str] | bytes
    _: KW_ONLY
    fps: float | Fraction | Decimal | None = None
    transcode: bool = False
    drop_streams: bool = False
    crf: int | None = None
    gop: int | None = None
    poster: bool | int | None = None

    def __post_init__(self) -> None:
        _check_file(self)


def _frame_rate(fps: Any) -> Fraction:
    """``fps`` as an exact fraction, or raise."""
    given = fps  # named in the messages as passed
    out_of_range = f"<mp4> needs fps from {MIN_FPS} to {MAX_FPS}, got {given!r}"
    if isinstance(fps, (np.integer, np.floating)):
        fps = fps.item()
    if isinstance(fps, Decimal):
        # The range is 1/1001 to 1000, so its exponent is -4 to 3; check that
        # first, as converting a huge exponent to a Fraction fails or hangs.
        if not fps.is_finite() or not -4 <= fps.adjusted() <= 3:
            raise DataJointError(out_of_range)
        fps = Fraction(fps)  # exact: Decimal("29.97") is 2997/100
    if isinstance(fps, bool) or not isinstance(fps, (int, float, Fraction)):
        msg = f"<mp4> needs fps as a number of frames per second, got {given!r}"
        raise DataJointError(msg)
    # the float nearest 1/1001 is a little less than 1/1001
    slowest = float(MIN_FPS) if isinstance(fps, float) else MIN_FPS
    if not math.isfinite(fps) or not slowest <= fps <= MAX_FPS:
        raise DataJointError(out_of_range)
    exact = Fraction(fps)
    rate = exact.limit_denominator(1001)
    if rate == 0 or abs(rate - exact) > exact / 10**6:
        msg = (
            f"<mp4> cannot write fps {given!r} as a frame rate; give it as a "
            "fractions.Fraction with a denominator of at most 1001"
        )
        raise DataJointError(msg)
    return rate


def _int_in(name: str, value: Any, low: int, high: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or not low <= value <= high
    ):
        msg = f"<mp4> needs {name} as an integer from {low} to {high}, got {value!r}"
        raise DataJointError(msg)
    return int(value)


def _check_poster(poster: Any) -> None:
    if poster is None or isinstance(poster, (bool, int, np.integer)):
        return
    msg = f"<mp4> needs poster as True, False, None, or a frame index, got {poster!r}"
    raise DataJointError(msg)


def _poster_index(poster: Any, count: int) -> int | None:
    """The frame to store as the poster, counted from 0, or None for no poster."""
    _check_poster(poster)
    if poster is None or poster is False:
        return None
    if poster is True:
        return 0
    if not -count <= poster < count:
        msg = f"<mp4> poster frame {poster} is out of range for {count} frames"
        raise DataJointError(msg)
    return int(poster) % count


def _shape_ok_frames_last(frames: npt.NDArray[Any]) -> bool:
    """Whether ``frames`` would be a valid video read with ``frame_axis=-1``."""
    shape = frames.shape
    if frames.ndim == 4 and shape[2] not in (1, 3):
        return False
    return (
        frames.ndim in (3, 4)
        and shape[-1] > 0
        and shape[0] > 0
        and shape[1] > 0
        and not shape[0] % 2
        and not shape[1] % 2
    )


def _check_video(value: Video) -> tuple[Fraction, npt.NDArray[np.uint8]]:
    """Raise unless ``value`` is a :class:`Video` the codec writes faithfully.

    Returns the frame rate and the frames, frames first, without a channel axis
    of length 1.
    """
    frames: Any = value.frames  # a dataclass field, not checked at runtime
    if not isinstance(frames, np.ndarray):
        msg = (
            f"<mp4> needs Video.frames as a numpy.ndarray, got {type(frames).__name__}"
        )
        raise DataJointError(msg)
    axis = value.frame_axis
    if isinstance(axis, bool) or axis not in (0, -1):
        msg = f"<mp4> needs frame_axis 0 or -1, got {axis!r}"
        raise DataJointError(msg)
    hint = ""
    if axis == 0 and _shape_ok_frames_last(frames):
        hint = (
            "; if the frames are on the last axis, as in (height, width, frames), "
            "(height, width, 1, frames), or (height, width, 3, frames), pass "
            "Video(..., frame_axis=-1)"
        )
    if frames.dtype != np.uint8:
        msg = (
            f"<mp4> stores uint8 frames, got {frames.dtype}; scale the frames "
            "to 0-255 and convert them, or store the array with <npy@>"
        )
        raise DataJointError(msg)
    color = 3 if axis == 0 else 2
    if not (frames.ndim == 3 or (frames.ndim == 4 and frames.shape[color] in (1, 3))):
        layouts = (
            "(frames, height, width), (frames, height, width, 1), or "
            "(frames, height, width, 3)"
            if axis == 0
            else "(height, width, frames), (height, width, 1, frames), or "
            "(height, width, 3, frames) with frame_axis=-1"
        )
        msg = (
            f"<mp4> requires frames of shape {layouts}, got shape {frames.shape}{hint}"
        )
        raise DataJointError(msg)
    if axis == -1:
        frames = np.moveaxis(frames, -1, 0)
    if frames.ndim == 4 and frames.shape[3] == 1:
        frames = frames[..., 0]  # one channel: grayscale
    count, height, width = frames.shape[:3]
    if count == 0 or height == 0 or width == 0:
        msg = f"<mp4> cannot store an empty video, got shape {frames.shape}"
        raise DataJointError(msg)
    if height % 2 or width % 2:
        msg = (
            f"<mp4> needs an even height and width, got {height} x {width}: H.264 "
            "with 4:2:0 chroma stores one color sample per 2 x 2 pixels. Crop the "
            "frames (e.g. frames[:, : h // 2 * 2, : w // 2 * 2]) or pad them "
            f"before inserting{hint}"
        )
        raise DataJointError(msg)
    _int_in("crf", value.crf, 1, 51)
    _int_in("gop", value.gop, 1, MAX_GOP)
    _check_poster(value.poster)
    _poster_index(value.poster, count)
    return _frame_rate(value.fps), frames


def _check_file(value: VideoFile) -> None:
    """Raise unless ``value`` is a :class:`VideoFile` with valid options."""
    source: Any = value.source
    if isinstance(source, (bytearray, memoryview)):
        source = bytes(source)
    if isinstance(source, bytes):
        if not source:
            msg = "<mp4> VideoFile.source is empty"
            raise DataJointError(msg)
    elif isinstance(source, (str, os.PathLike)):
        if not Path(source).is_file():
            msg = f"<mp4> VideoFile.source {os.fspath(source)!r} is not a file"
            raise DataJointError(msg)
    else:
        msg = (
            "<mp4> needs VideoFile.source as a path or bytes, got "
            f"{type(source).__name__}"
        )
        raise DataJointError(msg)
    if value.fps is not None:
        _frame_rate(value.fps)
    for name in ("transcode", "drop_streams"):
        if not isinstance(getattr(value, name), bool):
            msg = f"<mp4> needs VideoFile.{name} as True or False"
            raise DataJointError(msg)
    if not value.transcode and (value.crf is not None or value.gop is not None):
        msg = (
            "<mp4> crf and gop set how frames are encoded; a VideoFile is stored "
            "as encoded, so they apply only with transcode=True"
        )
        raise DataJointError(msg)
    if value.crf is not None:
        _int_in("crf", value.crf, 1, 51)
    if value.gop is not None:
        _int_in("gop", value.gop, 1, MAX_GOP)
    _check_poster(value.poster)


def _check_value(value: Any) -> None:
    if isinstance(value, np.ndarray):
        msg = (
            "<mp4> needs the frame rate with the frames: insert "
            "dj_mp4_codecs.Video(frames, fps=...) instead of a bare array"
        )
        raise DataJointError(msg)
    if isinstance(value, Video):
        _check_video(value)
    elif isinstance(value, VideoFile):
        _check_file(value)
    else:
        msg = (
            "<mp4> requires dj_mp4_codecs.Video or dj_mp4_codecs.VideoFile, got "
            f"{type(value).__name__}"
        )
        raise DataJointError(msg)
