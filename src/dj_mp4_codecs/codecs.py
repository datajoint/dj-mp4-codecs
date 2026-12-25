"""MP4 (H.264) codec implementation for DataJoint."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np
from datajoint import DataJointError
from datajoint.builtin_codecs import NpyRef, SchemaCodec
from datajoint.errors import MissingExternalFile

from ._format import _FIRST_READ, _check_leading
from ._png import decode_png, encode_png
from ._quality import Quality, quality
from ._read import read_frames
from ._values import (
    CODEC,
    ENCODE,
    REMUX,
    Video,
    VideoFile,
    _av,
    _check_value,
    _frame_rate,
    _poster_index,
)
from ._write import _write, _Written, encode_mp4

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import BinaryIO

    import numpy.typing as npt

__all__ = [
    "Mp4Codec",
    "Mp4Ref",
    "Quality",
    "Video",
    "VideoFile",
    "encode_mp4",
    "quality",
    "read_frames",
]


class Mp4Ref(NpyRef):  # type: ignore[misc]
    """
    Lazy reference to a video stored as an .mp4 file.

    Like :class:`NpyRef`, it gives the shape and dtype without I/O, and also
    the frame rate, keyframe interval, provenance, and poster from the stored
    metadata. ``ref[i]`` and ``ref[a:b]`` decode only the frames asked for,
    starting from the nearest keyframe before them; ``load()`` and
    ``numpy.asarray(ref)`` decode them all. Decoding needs PyAV; the metadata
    does not, nor do :attr:`file_size`, :meth:`read_head`, :meth:`open`, and
    :meth:`check`, which give the stored file's bytes.

    ``ref.size`` and ``ref.nbytes`` are, as for :class:`NpyRef` and NumPy
    arrays, the number of decoded values and their bytes; the stored file's
    length in bytes is :attr:`file_size`.

    The frame rate is :attr:`fps`, an exact :class:`~fractions.Fraction`, as
    in ``Video(fps=...)``; :attr:`rate` is the same value, named after the
    metadata key that stores it. :attr:`metadata` is a copy of the stored
    metadata, as written, with no defaults filled in.
    """

    __slots__ = ("_file_size",)

    def __init__(self, metadata: dict[str, Any], backend: Any) -> None:
        super().__init__(metadata, backend)
        self._file_size: int | None = None

    @property
    def metadata(self) -> dict[str, Any]:
        """
        A copy of the stored metadata, the JSON the database column holds.

        Changing the copy does not change the reference. Keys that earlier
        versions did not write are absent, not filled in: the properties
        (:attr:`provenance`, :attr:`file_size`, ...) give their defaults.
        """
        return copy.deepcopy(dict(self._meta))

    @property
    def size_recorded(self) -> bool:
        """
        Whether the metadata records the stored file's ``size``.

        False for rows written by earlier versions; :attr:`file_size` then
        asks the store.
        """
        return self._meta.get("size") is not None

    @property
    def fps(self) -> Fraction:
        """
        Frames per second, exactly, as a :class:`~fractions.Fraction`.

        From the metadata's ``rate``, or, for metadata without it, from its
        ``fps`` read as :class:`Video` reads a float rate.
        """
        rate = self._meta.get("rate")
        if rate is not None:
            return Fraction(rate)
        return _frame_rate(self._meta["fps"])

    @property
    def rate(self) -> Fraction:
        """The same exact frame rate as :attr:`fps`, named after the metadata's ``rate``."""
        return self.fps

    @property
    def gop(self) -> int | None:
        """The most frames from one keyframe to the next, or None if unknown."""
        gop = self._meta.get("gop")
        return None if gop is None else int(gop)

    @property
    def crf(self) -> int | None:
        """The x264 constant rate factor, or None for a remuxed video."""
        crf = self._meta.get("crf")
        return None if crf is None else int(crf)

    @property
    def provenance(self) -> str:
        """How the file was made: ``"encode"``, ``"remux"``, or ``"transcode"``."""
        return str(self._meta.get("provenance", ENCODE))

    @property
    def lossless(self) -> bool:
        """
        Whether the stored coded frames are the inserted ones (a remux).

        A lossless video decodes to exactly the frames its source decodes to.
        Its timing may still differ from the source's: see :attr:`retimed`.
        """
        return bool(self._meta.get("lossless", self.provenance == REMUX))

    @property
    def retimed(self) -> bool:
        """
        Whether ``VideoFile(..., fps=...)`` replaced the source's timing.

        True when the stored frame rate is not one the source's timestamps
        give, so the source's own timing is not kept.
        """
        return bool(self._meta.get("retimed", False))

    @property
    def poster_path(self) -> str | None:
        """The store path of the poster PNG, or None if there is none."""
        poster = self._meta.get("poster")
        return None if poster is None else str(poster)

    @property
    def poster_frame(self) -> int | None:
        """The index of the frame the poster shows, or None if there is none."""
        frame = self._meta.get("poster_frame")
        return None if frame is None or self.poster_path is None else int(frame)

    def poster(self) -> npt.NDArray[np.uint8]:
        """
        Download and decode the poster image.

        Returns
        -------
        numpy.ndarray
            ``uint8`` (height, width) or (height, width, 3).

        Raises
        ------
        DataJointError
            If the video was stored without a poster.
        """
        path = self.poster_path
        if path is None:
            msg = "<mp4> this video was stored without a poster"
            raise DataJointError(msg)
        return decode_png(self._backend.get_buffer(path))

    # The stored file

    @property
    def file_size(self) -> int:
        """
        The length of the stored MP4 file, in bytes.

        From the metadata's ``size``, recorded on insert; for metadata
        written by earlier versions, which lacks it, the store is asked once
        and the answer kept on the reference.
        """
        size = self._meta.get("size")
        if size is not None:
            return int(size)
        if self._file_size is None:
            sizer = getattr(self._backend, "size", None)
            if sizer is not None:
                with self._missing():
                    self._file_size = int(sizer(self.path))
            else:
                self._file_size = len(self._backend.get_buffer(self.path))
        return self._file_size

    @contextlib.contextmanager
    def _missing(self) -> Iterator[None]:
        """Raise ``MissingExternalFile``, as ``get_buffer`` does, for a missing file."""
        try:
            yield
        except FileNotFoundError:
            full_path = getattr(self._backend, "_full_path", None)
            where = self.path if full_path is None else full_path(self.path)
            msg = f"Missing external file {where}"
            raise MissingExternalFile(msg) from None

    def read_head(self, n: int = 65536) -> bytes:
        """
        The first ``n`` bytes of the stored file, or all of it if it is shorter.

        On stores whose file system reads byte ranges, such as S3 and local
        folders, only those bytes are read. Does not need PyAV.

        Raises
        ------
        MissingExternalFile
            If the stored file is missing.
        """
        count: Any = n  # checked at runtime, whatever its annotation
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or count < 0
        ):
            msg = f"read_head needs a number of bytes, 0 or more, got {count!r}"
            raise ValueError(msg)
        n = int(count)
        if n == 0:
            return b""
        if n > _FIRST_READ:
            # local files allocate the bytes asked for, so ask for no more
            # than the file holds
            n = min(n, self.file_size)
        backend = self._backend
        fs = getattr(backend, "fs", None)
        full_path = getattr(backend, "_full_path", None)
        if fs is not None and full_path is not None and hasattr(fs, "cat_file"):
            with self._missing():
                return bytes(fs.cat_file(full_path(self.path), start=0, end=n))
        with self.open() as file:
            return bytes(file.read(n))

    def open(self) -> BinaryIO:
        """
        Open the stored file for reading, as a binary file object.

        Use it as a context manager: ``with ref.open() as f: ...``. The file
        is seekable; on remote stores it reads byte ranges as they are needed.
        Does not need PyAV.

        Raises
        ------
        MissingExternalFile
            If the stored file is missing.
        """
        opener = getattr(self._backend, "open", None)
        if opener is None:
            return io.BytesIO(self._backend.get_buffer(self.path))
        with self._missing():
            return cast("BinaryIO", opener(self.path, "rb"))

    def check(self) -> None:
        """
        Check the stored file with :func:`check_mp4`.

        Reads the file's leading bytes, 64 KiB and then up to the end of its
        ``moov`` box: two reads at most for the files the codec writes. Never
        asks for more bytes than :attr:`file_size`. Does not need PyAV.

        Raises
        ------
        Mp4FormatError
            Naming the invariant that the stored file breaks.
        Mp4IncompleteError
            If the stored file ends before its ``moov`` box does.
        MissingExternalFile
            If the stored file is missing.
        """
        _check_leading(self.read_head, size=self.file_size)

    @overload
    def compare(
        self,
        original: Any,
        *,
        frame_axis: int = ...,
        return_frames: Literal[False] = ...,
    ) -> Quality: ...

    @overload
    def compare(
        self,
        original: Any,
        *,
        frame_axis: int = ...,
        return_frames: Literal[True],
    ) -> tuple[Quality, npt.NDArray[np.uint8]]: ...

    @overload
    def compare(
        self, original: Any, *, frame_axis: int = ..., return_frames: bool
    ) -> Quality | tuple[Quality, npt.NDArray[np.uint8]]: ...

    def compare(
        self, original: Any, *, frame_axis: int = 0, return_frames: bool = False
    ) -> Quality | tuple[Quality, npt.NDArray[np.uint8]]:
        """
        Decode every frame and compare it with the original, frame by frame.

        The decoded frames are not kept on the reference, unless :meth:`load`
        has already decoded them; pass ``return_frames=True`` to get them
        without decoding the video a second time. After :meth:`load`, the
        returned frames are the reference's own, as :meth:`frames` returns
        them, not a copy: writing into them changes what the reference
        returns later.

        Parameters
        ----------
        original : numpy.ndarray
            The frames that were inserted, in the layout given to
            :class:`Video` (``frame_axis``; a channel axis of length 1).
        frame_axis : int
            ``0`` or ``-1``, as for :class:`Video`.
        return_frames : bool
            Also return the decoded frames.

        Returns
        -------
        Quality, or (Quality, numpy.ndarray)
            Per-frame PSNR and peak absolute error; see :func:`quality`. With
            ``return_frames=True``, also the decoded frames, frames first,
            with the stored shape.
        """
        frames = np.asarray(original)
        if isinstance(frame_axis, bool) or frame_axis not in (0, -1):
            msg = f"<mp4> needs frame_axis 0 or -1, got {frame_axis!r}"
            raise DataJointError(msg)
        flag: Any = return_frames  # checked at runtime, whatever its annotation
        if not isinstance(flag, bool):
            msg = f"<mp4> needs return_frames as True or False, got {flag!r}"
            raise DataJointError(msg)
        if frames.dtype != np.uint8:
            msg = (
                f"<mp4> compares uint8 frames, got {frames.dtype} of shape "
                f"{frames.shape}"
            )
            raise DataJointError(msg)
        if frame_axis == -1 and frames.ndim:
            frames = np.moveaxis(frames, -1, 0)
        if frames.ndim == 4 and frames.shape[3] == 1:
            frames = frames[..., 0]
        if frames.shape != self.shape:
            msg = (
                f"<mp4> the original frames have shape {frames.shape}, the "
                f"stored video {self.shape}"
            )
            raise DataJointError(msg)
        decoded = self.frames()
        result = quality(frames, decoded)
        return (result, decoded) if return_frames else result

    # Frames

    def _loaded(self) -> npt.NDArray[np.uint8] | None:
        """The frames, if :meth:`load` has decoded them."""
        return cast("npt.NDArray[np.uint8] | None", self._cached)

    def _read(self, start: int, stop: int) -> npt.NDArray[np.uint8]:
        _av()  # before any download
        gray = len(self.shape) == 3
        opener = getattr(self._backend, "open", None)
        if opener is None:
            data = self._backend.get_buffer(self.path)
            return read_frames(data, start, stop, fps=self.fps, gray=gray)
        # reads only the byte ranges it needs from remote stores
        with self.open() as file:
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


def _poster_png(path: Path, written: _Written, index: int) -> bytes:
    """The PNG of frame ``index`` of the file at ``path``, as stored."""
    with path.open("rb") as file:
        image = read_frames(
            file, index, index + 1, fps=written.rate, gray=len(written.shape) == 3
        )[0]
    return encode_png(image)


class Mp4Codec(SchemaCodec):  # type: ignore[misc]
    """
    Schema-addressed storage for videos as H.264 .mp4 files.

    The ``<mp4@>`` codec stores videos as MP4 files that browsers play
    natively, using the same schema-addressed paths as ``<npy@>``:
    ``{schema_prefix}/{schema}/{table}/{pk}/{attribute}_{token}.mp4``.

    Store only - requires ``@`` modifier. Installing ``dj-mp4-codecs`` registers
    ``<mp4@>`` with DataJoint through the ``datajoint.codecs`` entry point.

    Values:
        - :class:`Video`: ``uint8`` frames, gray (frames, height, width) or RGB
          (frames, height, width, 3), with their frame rate. Encoded with x264,
          which is lossy: decoded frames are close to the inserted ones.
        - :class:`VideoFile`: an H.264 MP4 or MOV file, remuxed without
          re-encoding, so the stored file decodes to the same frames as the
          source; or with ``transcode=True``, re-encoded.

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
        - File format: see "Output format" in the README; :func:`check_mp4`
          checks it
        - Path: ``{schema_prefix}/{schema}/{table}/{pk}/{attribute}_{token}.mp4``,
          and the poster, if any, at the same path with ``.png``
        - Database column: JSON with ``{path, store, size, dtype, shape, fps,
          rate, codec, profile, pix_fmt, gop, crf, provenance, lossless,
          retimed}``,
          and ``{poster, poster_frame}`` with a poster

    Deletion: Requires garbage collection via ``dj.gc.GarbageCollector``, which
    finds the movie and its poster through :meth:`referenced_paths`.
    """

    name = "mp4"

    def validate(self, value: Any) -> None:
        """
        Validate that value is a :class:`Video` or :class:`VideoFile` the codec takes.

        A :class:`VideoFile` is only checked for its options here; its contents
        are checked when it is encoded.

        Raises
        ------
        DataJointError
            If value is not a Video of uint8 frames of shape (frames, height,
            width[, 3]) with even height and width, a frame rate from 1/1001 to
            1000, and a valid crf and gop; or a VideoFile with valid options.
        """
        _check_value(value)

    def encode(
        self,
        value: Any,
        *,
        key: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
        store_name: str | None = None,
    ) -> dict[str, Any]:
        """
        Write the video as MP4 and upload it, and its poster, to storage.

        Returns
        -------
        dict
            JSON metadata: ``{path, store, size, dtype, shape, fps, rate, codec,
            profile, pix_fmt, gop, crf, provenance, lossless, retimed}``, and
            ``{poster, poster_frame}`` with a poster.
        """
        _check_value(value)
        context = _require_context(context, "schema", "table", "field", "config")
        config = context["config"]
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "video.mp4"
            written = _write(value, local)
            poster = _poster_index(value.poster, written.shape[0])
            png = None if poster is None else _poster_png(local, written, poster)
            path, _ = self._build_path(
                context["schema"],
                context["table"],
                context["field"],
                _primary_key(key),
                ext=".mp4",
                store_name=store_name,
                config=config,
            )
            size = local.stat().st_size
            backend = self._get_backend(store_name, config=config)
            backend.put_file(local, path)
        resolve = getattr(config, "resolve_store_name", None)
        stored = {
            "path": path,
            "store": resolve(store_name) if resolve else store_name,
            "size": size,
            "dtype": "uint8",
            "shape": list(written.shape),
            "fps": float(written.rate),
            "rate": str(written.rate),
            "codec": CODEC,
            "profile": written.profile,
            "pix_fmt": written.pix_fmt,
            "gop": written.gop,
            "crf": written.crf,
            "provenance": written.provenance,
            "lossless": written.provenance == REMUX,
            "retimed": written.retimed,
        }
        if png is not None:
            poster_path = _poster_path(path)
            backend.put_buffer(png, poster_path)
            stored["poster"] = poster_path
            stored["poster_frame"] = poster
        return stored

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

    def referenced_paths(self, stored: Any) -> list[tuple[str, str | None]]:
        """
        The store paths a stored value references: the movie, and its poster.

        Garbage collection calls this on the stored metadata, so the poster
        counts as referenced while its row exists and as an orphan after.
        """
        value = stored
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except (TypeError, ValueError):
                return []
        if not isinstance(value, dict) or "path" not in value:
            return []
        store = value.get("store")
        paths = [(value["path"], store)]
        if value.get("poster"):
            paths.append((value["poster"], store))
        return paths


def _poster_path(path: str) -> str:
    """The poster's path: the movie's, with ``.png`` for ``.mp4``."""
    return path.removesuffix(".mp4") + ".png"
