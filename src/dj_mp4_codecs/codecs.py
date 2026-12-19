"""MP4 (H.264) codec implementation for DataJoint."""

from __future__ import annotations

import io
import math
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from datajoint import DataJointError
from datajoint.builtin_codecs import NpyRef, SchemaCodec

if TYPE_CHECKING:
    from types import ModuleType
    from typing import BinaryIO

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

# Every file carries these; the decoder and the tests rely on them.
CODEC = "h264"
PROFILE = "high"
PIX_FMT = "yuv420p"
# x264 settings: a keyframe exactly every `gop` frames and no B-frames, so a frame's
# decode order is its display order and a read never starts more than `gop - 1`
# frames before the frame asked for. The color tags say what the conversion from
# RGB used (BT.601, limited range), so players convert back the same way.
_X264_PARAMS = (
    "scenecut=0:bframes=0:colorprim=smpte170m:transfer=smpte170m:"
    "colormatrix=smpte170m:range=tv"
)


def _av() -> ModuleType:
    """Import PyAV, or say how to install it."""
    try:
        import av  # noqa: PLC0415
    except ImportError as error:  # pragma: no cover - av is a dependency
        msg = (
            "<mp4> needs PyAV (the `av` package) to read and write MP4 files; "
            "install it with `pip install av` or reinstall dj-mp4-codecs"
        )
        raise ImportError(msg) from error
    return av


@dataclass(frozen=True)
class Video:
    """
    Frames and the frame rate to play them at: the value ``<mp4@>`` stores.

    An array alone does not say how fast to play it, so the codec takes the
    frames together with ``fps`` and refuses a bare array.

    Parameters
    ----------
    frames : numpy.ndarray
        ``uint8`` array of shape (frames, height, width) for grayscale video, or
        (frames, height, width, 3) for RGB. Height and width must be even.
    fps : int, float, or fractions.Fraction
        Frames per second, from 1/1001 to 1000. Any rate in that range is
        accepted, however slow; check the units if it is below 1. Use
        ``Fraction(30000, 1001)`` for NTSC rates; a float is read as the nearest fraction with a
        denominator of at most 1001.
    crf : int
        x264 constant rate factor, 1 to 51; lower is better quality and larger files.
    gop : int
        Frames from one keyframe to the next, 1 to 600. A read of frame ``i``
        decodes at most ``gop`` frames, from the keyframe at or before ``i``.
    """

    frames: npt.NDArray[np.uint8]
    fps: float | Fraction
    crf: int = DEFAULT_CRF
    gop: int = DEFAULT_GOP


def _frame_rate(fps: Any) -> Fraction:
    """``fps`` as an exact fraction, or raise."""
    if isinstance(fps, (np.integer, np.floating)):
        fps = fps.item()
    if isinstance(fps, bool) or not isinstance(fps, (int, float, Fraction)):
        msg = f"<mp4> needs fps as a number of frames per second, got {fps!r}"
        raise DataJointError(msg)
    if not math.isfinite(fps) or not MIN_FPS <= fps <= MAX_FPS:
        msg = f"<mp4> needs fps from {MIN_FPS} to {MAX_FPS}, got {fps!r}"
        raise DataJointError(msg)
    exact = Fraction(fps)
    rate = exact.limit_denominator(1001)
    if rate == 0 or abs(rate - exact) > exact / 10**6:
        msg = (
            f"<mp4> cannot write fps {fps!r} as a frame rate; give it as a "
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


def _check_video(value: Any) -> Fraction:
    """Raise unless ``value`` is a :class:`Video` the codec writes faithfully; return its rate."""
    if isinstance(value, np.ndarray):
        msg = (
            "<mp4> needs the frame rate with the frames: insert "
            "dj_mp4_codecs.Video(frames, fps=...) instead of a bare array"
        )
        raise DataJointError(msg)
    if not isinstance(value, Video):
        msg = f"<mp4> requires dj_mp4_codecs.Video, got {type(value).__name__}"
        raise DataJointError(msg)
    frames: Any = value.frames  # a dataclass field, not checked at runtime
    if not isinstance(frames, np.ndarray):
        msg = (
            f"<mp4> needs Video.frames as a numpy.ndarray, got {type(frames).__name__}"
        )
        raise DataJointError(msg)
    if frames.dtype != np.uint8:
        msg = (
            f"<mp4> stores uint8 frames, got {frames.dtype}; scale the frames "
            "to 0-255 and convert them, or store the array with <npy@>"
        )
        raise DataJointError(msg)
    if not (frames.ndim == 3 or (frames.ndim == 4 and frames.shape[3] == 3)):
        msg = (
            "<mp4> requires frames of shape (frames, height, width) or "
            f"(frames, height, width, 3), got shape {frames.shape}"
        )
        raise DataJointError(msg)
    count, height, width = frames.shape[:3]
    if count == 0 or height == 0 or width == 0:
        msg = f"<mp4> cannot store an empty video, got shape {frames.shape}"
        raise DataJointError(msg)
    if height % 2 or width % 2:
        msg = (
            f"<mp4> needs an even height and width, got {height} x {width}: H.264 "
            "with 4:2:0 chroma stores one color sample per 2 x 2 pixels. Crop the "
            "frames (e.g. frames[:, : h // 2 * 2, : w // 2 * 2]) or pad them "
            "before inserting"
        )
        raise DataJointError(msg)
    _int_in("crf", value.crf, 1, 51)
    _int_in("gop", value.gop, 1, MAX_GOP)
    return _frame_rate(value.fps)


def encode_mp4(video: Video) -> bytes:
    """
    Encode a :class:`Video` as an H.264 MP4 file.

    The file has one video track, H.264 High profile, ``yuv420p``, at a constant
    frame rate, with a keyframe every ``video.gop`` frames, no B-frames, and the
    ``moov`` box before ``mdat`` so that browsers start playing before the whole
    file has arrived. The encoding is lossy.

    Returns
    -------
    bytes
        A complete MP4 file.
    """
    rate = _check_video(video)
    av = _av()
    frames = video.frames
    try:
        return _encode(av, frames, rate, video)
    except av.error.FFmpegError as error:
        msg = f"<mp4> encoding failed: {error}"
        raise DataJointError(msg) from error


def _encode(av: ModuleType, frames: Any, rate: Fraction, video: Video) -> bytes:
    """Write ``frames`` as an MP4 file and return its bytes."""
    gray = frames.ndim == 3
    height, width = frames.shape[1:3]
    with tempfile.TemporaryDirectory() as tmp:
        # FFmpeg moves moov to the front by rereading the finished file by name
        path = Path(tmp) / "video.mp4"
        with av.open(
            str(path), "w", format="mp4", options={"movflags": "+faststart"}
        ) as container:
            stream = container.add_stream("libx264", rate=rate)
            stream.width, stream.height = width, height
            stream.pix_fmt = PIX_FMT
            stream.time_base = 1 / rate
            stream.codec_context.gop_size = video.gop
            stream.codec_context.max_b_frames = 0
            stream.options = {
                "profile": PROFILE,
                "preset": "medium",
                "crf": str(video.crf),
                "x264-params": _X264_PARAMS,
            }
            for index, image in enumerate(frames):
                frame = av.VideoFrame.from_ndarray(
                    np.ascontiguousarray(image), format="gray" if gray else "rgb24"
                )
                frame = frame.reformat(format=PIX_FMT)
                frame.pts = index
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        return path.read_bytes()


def read_frames(
    file: BinaryIO | bytes,
    start: int,
    stop: int,
    *,
    fps: float | Fraction,
    gray: bool,
) -> npt.NDArray[np.uint8]:
    """
    Decode frames ``start`` to ``stop - 1`` of an MP4 file.

    Seeks to the keyframe at or before ``start`` and decodes from there, so a
    read decodes at most ``gop - 1`` frames it does not return.

    Parameters
    ----------
    file : file-like or bytes
        A seekable binary file, or the whole file's bytes.
    start, stop : int
        The frames to return, counted from 0.
    fps : int, float, or fractions.Fraction
        The frame rate the file was written at, which maps timestamps to frames.
    gray : bool
        Return (frames, height, width) from the luma plane, instead of
        (frames, height, width, 3) RGB.

    Returns
    -------
    numpy.ndarray
        ``uint8`` frames.
    """
    av = _av()
    rate = _frame_rate(fps)
    if isinstance(file, bytes):
        file = io.BytesIO(file)
    images: list[npt.NDArray[np.uint8]] = []
    with av.open(file, "r") as container:
        stream = container.streams.video[0]
        time_base = stream.time_base
        if start > 0:
            container.seek(
                round(Fraction(start) / rate / time_base),
                stream=stream,
                backward=True,
                any_frame=False,
            )
        for frame in container.decode(stream):
            index = round(frame.pts * time_base * rate)
            if index < start:
                continue
            if index >= stop:
                break
            images.append(frame.to_ndarray(format="gray" if gray else "rgb24"))
    if len(images) != stop - start:
        msg = (
            f"<mp4> decoded {len(images)} frames, expected {stop - start} "
            f"(frames {start}..{stop - 1}); the stored file may be truncated"
        )
        raise DataJointError(msg)
    return np.stack(images)


class Mp4Ref(NpyRef):  # type: ignore[misc]
    """
    Lazy reference to a video stored as an .mp4 file.

    Like :class:`NpyRef`, it gives the shape and dtype without I/O. ``ref[i]``
    and ``ref[a:b]`` decode only the frames asked for, starting from the nearest
    keyframe before them; ``load()`` and ``numpy.asarray(ref)`` decode them all.
    Decoded frames are close to, not equal to, the inserted frames.
    """

    __slots__ = ()

    @property
    def fps(self) -> Fraction:
        """Frames per second, as stored."""
        return Fraction(self._meta["rate"])

    @property
    def gop(self) -> int:
        """Frames from one keyframe to the next."""
        return int(self._meta["gop"])

    def _loaded(self) -> npt.NDArray[np.uint8] | None:
        """The frames, if :meth:`load` has decoded them."""
        return cast("npt.NDArray[np.uint8] | None", self._cached)

    def _read(self, start: int, stop: int) -> npt.NDArray[np.uint8]:
        gray = len(self.shape) == 3
        opener = getattr(self._backend, "open", None)
        if opener is None:
            data = self._backend.get_buffer(self.path)
            return read_frames(data, start, stop, fps=self.fps, gray=gray)
        # reads only the byte ranges it needs from remote stores
        with opener(self.path, "rb") as file:
            return read_frames(file, start, stop, fps=self.fps, gray=gray)

    def frames(self, start: int = 0, stop: int | None = None) -> npt.NDArray[np.uint8]:
        """
        Decode frames ``start`` to ``stop - 1``.

        Returns
        -------
        numpy.ndarray
            ``uint8`` array of shape (stop - start, height, width[, 3]).
        """
        start, stop, _ = slice(start, stop).indices(self.shape[0])
        if stop <= start:
            return np.empty((0, *self.shape[1:]), np.uint8)
        cached = self._loaded()
        if cached is not None:
            return cached[start:stop]
        return self._read(start, stop)

    def frame(self, index: int) -> npt.NDArray[np.uint8]:
        """Decode one frame; negative indices count from the end."""
        count = self.shape[0]
        if not -count <= index < count:
            msg = f"frame {index} is out of range for a video of {count} frames"
            raise IndexError(msg)
        index %= count
        frame: npt.NDArray[np.uint8] = self.frames(index, index + 1)[0]
        return frame

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            return self.frame(int(key))
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            if step > 0:
                return self.frames(start, stop)[::step]
        return self.load()[key]

    def load(self, mmap_mode: str | None = None) -> npt.NDArray[np.uint8]:
        """
        Download and decode every frame.

        Parameters
        ----------
        mmap_mode : None
            Memory mapping is not supported for MP4 files.

        Returns
        -------
        numpy.ndarray
            ``uint8`` frames, with the shape they were stored with.
        """
        if mmap_mode is not None:
            msg = "<mp4> videos cannot be memory-mapped"
            raise DataJointError(msg)
        cached = self._loaded()
        if cached is None:
            cached = self._read(0, self.shape[0]).reshape(self.shape)
            self._cached = cached  # type: ignore[misc]  # slot of NpyRef
        return cached

    def __repr__(self) -> str:
        status = "loaded" if self.is_loaded else "not loaded"
        return f"Mp4Ref(shape={self.shape}, fps={self.fps}, {status})"


def _require_context(context: dict[str, Any] | None, *names: str) -> dict[str, Any]:
    """
    Return ``context``, checked to carry ``names``.

    DataJoint 2.3.4 and later pass ``context`` to every codec that declares it:
    ``schema``, ``table``, ``field``, and ``config`` on insert, ``config`` on
    fetch. The codec reads them there only, never from underscore keys in ``key``.
    """
    missing = [n for n in names if context is None or context.get(n) is None]
    if context is None or missing:
        msg = (
            "<mp4> needs the context that DataJoint 2.3.4 and later pass to codecs "
            f"(missing: {', '.join(missing)}); install datajoint>=2.3.4"
        )
        raise DataJointError(msg)
    return context


def _primary_key(key: dict[str, Any] | None) -> dict[str, Any]:
    """The primary key values in ``key``, without the underscore keys DataJoint 2.3 adds."""
    return {k: v for k, v in (key or {}).items() if not k.startswith("_")}


class Mp4Codec(SchemaCodec):  # type: ignore[misc]
    """
    Schema-addressed storage for videos as H.264 .mp4 files.

    The ``<mp4@>`` codec stores ``uint8`` frame stacks as MP4 files that browsers
    play natively, using the same schema-addressed paths as ``<npy@>``:
    ``{schema_prefix}/{schema}/{table}/{pk}/{attribute}_{token}.mp4``.
    H.264 with 4:2:0 chroma is lossy: decoded frames are close to the inserted
    ones, not equal to them. Store data that must come back exactly with
    ``<npy@>``.

    Store only - requires ``@`` modifier. Installing ``dj-mp4-codecs`` registers
    ``<mp4@>`` with DataJoint through the ``datajoint.codecs`` entry point.

    Values are :class:`Video` objects, which carry the frame rate:
        - ``uint8`` frames of shape (frames, height, width): grayscale
        - ``uint8`` frames of shape (frames, height, width, 3): RGB

    Height and width must be even. Other values are refused.

    Example::

        @schema
        class Recording(dj.Manual):
            definition = '''
            recording_id : int32
            ---
            movie : <mp4@>
            '''

        Recording.insert1({'recording_id': 1, 'movie': Video(frames, fps=30)})

        ref = (Recording & key).fetch1('movie')   # Mp4Ref (lazy)
        ref.shape, ref.fps                        # no download
        ref[100:110]                              # decodes from the keyframe before 100

    Storage Details:
        - File format: MP4, one H.264 High profile video track, yuv420p, constant
          frame rate, moov before mdat
        - Path: ``{schema_prefix}/{schema}/{table}/{pk}/{attribute}_{token}.mp4``
        - Database column: JSON with
          ``{path, store, dtype, shape, fps, rate, codec, profile, pix_fmt, gop, crf}``

    Deletion: Requires garbage collection via ``dj.gc.GarbageCollector``.
    """

    name = "mp4"

    def validate(self, value: Any) -> None:
        """
        Validate that value is a :class:`Video` the codec writes faithfully.

        Raises
        ------
        DataJointError
            If value is not a Video of uint8 frames of shape (frames, height,
            width[, 3]) with even height and width, a frame rate from 1/1001 to
            1000, and a valid crf and gop.
        """
        _check_video(value)

    def encode(
        self,
        value: Any,
        *,
        key: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
        store_name: str | None = None,
    ) -> dict[str, Any]:
        """
        Encode the video as MP4 and upload it to storage.

        Returns
        -------
        dict
            JSON metadata: ``{path, store, dtype, shape, fps, rate, codec,
            profile, pix_fmt, gop, crf}``.
        """
        rate = _check_video(value)
        context = _require_context(context, "schema", "table", "field", "config")
        config = context["config"]
        data = encode_mp4(value)
        path, _ = self._build_path(
            context["schema"],
            context["table"],
            context["field"],
            _primary_key(key),
            ext=".mp4",
            store_name=store_name,
            config=config,
        )
        backend = self._get_backend(store_name, config=config)
        backend.put_buffer(data, path)
        resolve = getattr(config, "resolve_store_name", None)
        return {
            "path": path,
            "store": resolve(store_name) if resolve else store_name,
            "dtype": "uint8",
            "shape": list(value.frames.shape),
            "fps": float(rate),
            "rate": str(rate),
            "codec": CODEC,
            "profile": PROFILE,
            "pix_fmt": PIX_FMT,
            "gop": int(value.gop),
            "crf": int(value.crf),
        }

    def decode(
        self,
        stored: dict[str, Any],
        *,
        key: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
    ) -> Mp4Ref:
        """Create a lazy Mp4Ref from stored metadata."""
        del key  # the stored metadata locates the file
        config = _require_context(context, "config")["config"]
        backend = self._get_backend(stored.get("store"), config=config)
        return Mp4Ref(stored, backend)
