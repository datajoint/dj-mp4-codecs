"""Writing files in the codec's format: encoding, remuxing, transcoding."""

from __future__ import annotations

import io
import itertools
import os
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from datajoint import DataJointError

from ._format import Mp4FormatError, Mp4IncompleteError, check_mp4
from ._values import (
    _REMUX_PIX_FMTS,
    _X264_PARAMS,
    CODEC,
    DEFAULT_CRF,
    DEFAULT_GOP,
    ENCODE,
    MAX_FPS,
    MIN_FPS,
    PIX_FMT,
    PROFILE,
    REMUX,
    TRANSCODE,
    Video,
    VideoFile,
    _av,
    _check_value,
    _check_video,
    _frame_rate,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from types import ModuleType

    import numpy.typing as npt


@dataclass(frozen=True)
class _Written:
    """What :func:`_write` wrote, for the stored metadata."""

    shape: tuple[int, ...]
    rate: Fraction
    gop: int
    crf: int | None
    provenance: str
    profile: str
    pix_fmt: str


def _write(value: Video | VideoFile, path: Path) -> _Written:
    """Write ``value`` to ``path`` as a file in the codec's format; check it."""
    _check_value(value)
    av = _av()
    try:
        if isinstance(value, Video):
            written = _write_video(av, value, path)
        else:
            written = _write_file(av, value, path)
    except av.error.FFmpegError as error:
        msg = f"<mp4> encoding failed: {error}"
        raise DataJointError(msg) from error
    try:
        _check_written(path)
    except Mp4FormatError as error:
        hint = (
            "; pass transcode=True to re-encode it"
            if written.provenance == REMUX
            else ""
        )
        msg = f"<mp4> the source cannot be stored in the codec's format: {error}{hint}"
        raise DataJointError(msg) from error
    return written


def _check_written(path: Path) -> None:
    """Run :func:`check_mp4` on the leading bytes of the file at ``path``."""
    length = 1 << 16
    with path.open("rb") as file:
        while True:
            file.seek(0)
            head = file.read(length)
            try:
                check_mp4(head)
            except Mp4IncompleteError as error:
                if len(head) < length or error.needed is None:
                    raise
                length = max(error.needed, 2 * length)
            else:
                return


def _encode_frames(
    av: ModuleType,
    images: Iterable[npt.NDArray[np.uint8]],
    path: Path,
    *,
    rate: Fraction,
    crf: int,
    gop: int,
    width: int,
    height: int,
) -> int:
    """Encode ``images`` to an MP4 file at ``path``; return how many there were."""
    count = 0
    # FFmpeg moves moov to the front by rereading the finished file by name, so
    # this writes a real file, never a file object.
    with av.open(
        str(path), "w", format="mp4", options={"movflags": "+faststart"}
    ) as container:
        stream = container.add_stream("libx264", rate=rate)
        stream.width, stream.height = width, height
        stream.pix_fmt = PIX_FMT
        stream.time_base = 1 / rate
        stream.codec_context.gop_size = gop
        stream.codec_context.max_b_frames = 0
        stream.options = {
            "profile": PROFILE,
            "preset": "medium",
            "crf": str(crf),
            "x264-params": _X264_PARAMS,
        }
        for image in images:
            frame = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(image),
                format="gray" if image.ndim == 2 else "rgb24",
            )
            frame = frame.reformat(format=PIX_FMT)
            frame.pts = count
            container.mux(stream.encode(frame))
            count += 1
        container.mux(stream.encode())
    return count


def _write_video(av: ModuleType, video: Video, path: Path) -> _Written:
    rate, frames = _check_video(video)
    height, width = frames.shape[1:3]
    _encode_frames(
        av,
        frames,
        path,
        rate=rate,
        crf=video.crf,
        gop=video.gop,
        width=width,
        height=height,
    )
    return _Written(
        shape=frames.shape,
        rate=rate,
        gop=int(video.gop),
        crf=int(video.crf),
        provenance=ENCODE,
        profile=PROFILE,
        pix_fmt=PIX_FMT,
    )


def encode_mp4(value: Video | VideoFile) -> bytes:
    """
    Write a :class:`Video` or :class:`VideoFile` as an MP4 file in the codec's format.

    A :class:`Video` is encoded as H.264 High profile, ``yuv420p``, at a constant
    frame rate, with a keyframe every ``video.gop`` frames and no B-frames. A
    :class:`VideoFile` is remuxed, or with ``transcode=True`` re-encoded the
    same way. Either way the file has one video track and the ``moov`` box
    before ``mdat``, so that browsers start playing before the whole file has
    arrived. Encoding is lossy; remuxing is not.

    Returns
    -------
    bytes
        A complete MP4 file.

    Raises
    ------
    DataJointError
        If the value is refused.
    ImportError
        If PyAV is not installed.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "video.mp4"
        _write(value, path)
        return path.read_bytes()


# Already-encoded input


@dataclass(frozen=True)
class _Probe:
    """The video stream of a source file, as remuxing needs it."""

    rate: Fraction
    ranks: list[int]  # display index of each packet, in decode order
    keyframes: list[int]  # display indices of the keyframes
    width: int
    height: int
    profile: str
    pix_fmt: str


def _open_source(av: ModuleType, source: Any) -> Any:
    if isinstance(source, (bytes, bytearray, memoryview)):
        return av.open(io.BytesIO(bytes(source)), "r")
    return av.open(os.fspath(source), "r")


def _transcode_hint(value: VideoFile) -> str:
    return "" if value.transcode else "; pass transcode=True to re-encode it"


def _probe(av: ModuleType, value: VideoFile) -> _Probe:
    """Read the source's stream layout and timestamps, refusing what cannot be stored."""
    hint = _transcode_hint(value)
    try:
        container = _open_source(av, value.source)
    except av.error.FFmpegError as error:
        msg = f"<mp4> cannot read the video file: {error}"
        raise DataJointError(msg) from error
    with container:
        videos = list(container.streams.video)
        if len(videos) != 1:
            msg = (
                f"<mp4> needs a file with one video stream, got {len(videos)}; "
                "extract the one to store first"
            )
            raise DataJointError(msg)
        others = sorted({s.type for s in container.streams if s.type != "video"})
        if others and not value.drop_streams:
            msg = (
                f"<mp4> stores one video track and nothing else; the file also "
                f"has {', '.join(others)} streams. Pass VideoFile(..., "
                "drop_streams=True) to store the video alone"
            )
            raise DataJointError(msg)
        stream = videos[0]
        context = stream.codec_context
        width, height = context.width, context.height
        pix_fmt = context.pix_fmt or "unknown"
        if not value.transcode:
            formats = set(container.format.name.split(","))
            if not formats & {"mov", "mp4"}:
                msg = f"<mp4> remuxes MP4 and MOV files, got {container.format.name}{hint}"
                raise DataJointError(msg)
            if context.name != CODEC:
                msg = f"<mp4> stores H.264 video, got {context.name}{hint}"
                raise DataJointError(msg)
            if pix_fmt not in _REMUX_PIX_FMTS:
                msg = (
                    "<mp4> stores H.264 with 4:2:0 chroma at 8 bits per sample "
                    f"(yuv420p), got {pix_fmt}{hint}"
                )
                raise DataJointError(msg)
        if not width or not height or width % 2 or height % 2:
            msg = (
                f"<mp4> needs an even height and width, got {height} x {width}: "
                "H.264 with 4:2:0 chroma stores one color sample per 2 x 2 "
                "pixels. Crop or pad the video to an even size first"
            )
            raise DataJointError(msg)
        time_base = stream.time_base
        pts: list[int] = []
        keys: list[bool] = []
        durations: list[int] = []
        discard = False
        for packet in container.demux(stream):
            if packet.size == 0 and packet.pts is None:
                continue  # the end of the stream
            if packet.pts is None or time_base is None:
                msg = f"<mp4> the video has frames without timestamps{hint}"
                raise DataJointError(msg)
            pts.append(packet.pts)
            keys.append(packet.is_keyframe)
            durations.append(packet.duration or 0)
            discard = discard or packet.is_discard
        profile = (context.profile or "unknown").lower()
    if not pts:
        msg = "<mp4> the video file holds no frames"
        raise DataJointError(msg)
    order = sorted(pts)
    if len(set(order)) != len(order):
        msg = f"<mp4> the video has frames with the same timestamp{hint}"
        raise DataJointError(msg)
    if not value.transcode:
        if discard:
            msg = (
                "<mp4> the file's edit list hides some of its frames, so "
                f"copying the frames would show more than the file does{hint}"
            )
            raise DataJointError(msg)
        if not keys[0] or pts[0] != order[0]:
            msg = f"<mp4> the video does not start with a keyframe{hint}"
            raise DataJointError(msg)
    rank = {p: i for i, p in enumerate(order)}
    ranks = [rank[p] for p in pts]
    keyframes = sorted(rank[p] for p, key in zip(pts, keys, strict=True) if key)
    if value.fps is not None:
        rate = _frame_rate(value.fps)
    else:
        rate = _source_rate(order, durations, Fraction(time_base))
    return _Probe(rate, ranks, keyframes, width, height, profile, pix_fmt)


def _source_rate(
    order: list[int], durations: list[int], time_base: Fraction
) -> Fraction:
    """The exact frame rate of evenly spaced timestamps, or raise."""
    steps = {b - a for a, b in itertools.pairwise(order)}
    if not steps:  # one frame: its duration says the rate
        steps = {durations[0]} if durations[0] > 0 else set()
    if len(steps) != 1:
        detail = (
            "a single frame without a duration"
            if not steps
            else f"{len(steps)} different intervals between frames"
        )
        msg = (
            f"<mp4> the video has no constant frame rate ({detail}); pass "
            "VideoFile(..., fps=...) to retime its frames at a constant rate"
        )
        raise DataJointError(msg)
    rate = 1 / (steps.pop() * time_base)
    if not MIN_FPS <= rate <= MAX_FPS or rate.numerator >= 2**31:
        msg = (
            f"<mp4> the video's frame rate {rate} is outside {MIN_FPS} to "
            f"{MAX_FPS}, or too finely divided to store; pass "
            "VideoFile(..., fps=...) to retime its frames"
        )
        raise DataJointError(msg)
    return rate


def _write_file(av: ModuleType, value: VideoFile, path: Path) -> _Written:
    probe = _probe(av, value)
    if value.transcode:
        return _transcode(av, value, probe, path)
    return _remux(av, value, probe, path)


def _remux(av: ModuleType, value: VideoFile, probe: _Probe, path: Path) -> _Written:
    """Copy the coded frames into the codec's format, retimed at ``probe.rate``."""
    count = len(probe.ranks)
    # Timestamps in frames: a frame's pts is its display index; the dts of the
    # k-th frame in decode order is k minus the smallest shift that keeps every
    # dts at or below its pts. For evenly spaced sources these are the
    # source's own timestamps, rescaled.
    delay = max(0, *(k - r for k, r in enumerate(probe.ranks)))
    time_base = 1 / probe.rate
    with (
        _open_source(av, value.source) as source,
        av.open(
            str(path), "w", format="mp4", options={"movflags": "+faststart"}
        ) as out,
    ):
        stream = source.streams.video[0]
        target = out.add_stream_from_template(stream)
        target.time_base = time_base
        index = 0
        for packet in source.demux(stream):
            if packet.size == 0 and packet.pts is None:
                continue
            if index >= count:
                break
            packet.stream = target
            packet.time_base = time_base
            packet.pts = probe.ranks[index]
            packet.dts = index - delay
            packet.duration = 1
            out.mux(packet)
            index += 1
    if index != count:  # pragma: no cover - the file changed between reads
        msg = f"<mp4> read {index} frames from the video file, expected {count}"
        raise DataJointError(msg)
    return _Written(
        shape=(count, probe.height, probe.width, 3),
        rate=probe.rate,
        gop=_longest_gop(probe.keyframes, count),
        crf=None,
        provenance=REMUX,
        profile=probe.profile,
        pix_fmt=probe.pix_fmt,
    )


def _longest_gop(keyframes: list[int], count: int) -> int:
    """The most frames from a keyframe to the next one, or to the end."""
    bounds = [*keyframes, count]
    return max(b - a for a, b in itertools.pairwise(bounds))


def _transcode(av: ModuleType, value: VideoFile, probe: _Probe, path: Path) -> _Written:
    """Decode the source and encode its frames as :class:`Video` frames are."""
    crf = DEFAULT_CRF if value.crf is None else value.crf
    gop = DEFAULT_GOP if value.gop is None else value.gop

    def images() -> Iterator[npt.NDArray[np.uint8]]:
        with _open_source(av, value.source) as source:
            for frame in source.decode(source.streams.video[0]):
                image: npt.NDArray[np.uint8] = frame.to_ndarray(format="rgb24")
                if image.shape[:2] != (probe.height, probe.width):
                    msg = "<mp4> the video changes size between frames"
                    raise DataJointError(msg)
                yield image

    count = _encode_frames(
        av,
        images(),
        path,
        rate=probe.rate,
        crf=crf,
        gop=gop,
        width=probe.width,
        height=probe.height,
    )
    if count == 0:
        msg = "<mp4> the video file holds no frames that decode"
        raise DataJointError(msg)
    return _Written(
        shape=(count, probe.height, probe.width, 3),
        rate=probe.rate,
        gop=gop,
        crf=crf,
        provenance=TRANSCODE,
        profile=PROFILE,
        pix_fmt=PIX_FMT,
    )
