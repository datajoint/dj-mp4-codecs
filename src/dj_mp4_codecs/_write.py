"""Writing files in the codec's format: encoding, remuxing, transcoding."""

from __future__ import annotations

import io
import itertools
import math
import os
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from datajoint import DataJointError

from ._format import Mp4FormatError, _Bits, _check_leading, _parse_sps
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
    _poster_index,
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
    retimed: bool = False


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
    with path.open("rb") as file:

        def read(length: int) -> bytes:
            file.seek(0)
            return file.read(length)

        _check_leading(read)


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
        stream.time_base = 1 / rate
        # Encoder settings go on the codec context: PyAV 19 deprecates setting
        # them through the stream, and every PyAV the codec supports has them.
        context = stream.codec_context
        context.width, context.height = width, height
        context.pix_fmt = PIX_FMT
        context.gop_size = gop
        context.max_b_frames = 0
        context.options = {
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

    The file is the movie alone: a ``poster`` is checked to be in range but
    not written, since a poster is a separate PNG file that only the codec
    stores.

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

    index: int  # the video stream's index in the source
    rate: Fraction
    retimed: bool  # whether `rate` is not the rate of the source's timestamps
    ranks: list[int]  # display index of each packet, in decode order
    keyframes: list[int]  # display indices of the keyframes
    width: int
    height: int
    profile: str
    pix_fmt: str


def _open_source(av: ModuleType, source: Any) -> Any:
    if isinstance(source, (bytes, bytearray, memoryview)):
        return av.open(io.BytesIO(bytes(source)), "r")
    # absolute, as FFmpeg reads "12:30.mp4" as a protocol named 12
    return av.open(str(Path(os.fspath(source)).absolute()), "r")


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
        # an attached picture (cover art) is a still image, not a video
        videos = [s for s in container.streams.video if not _attached_picture(av, s)]
        if len(videos) != 1:
            msg = (
                f"<mp4> needs a file with one video stream, got {len(videos)}; "
                "extract the one to store first"
            )
            raise DataJointError(msg)
        others = sorted(
            {
                "attached picture" if s.type == "video" else s.type
                for s in container.streams
                if s.index != videos[0].index
            }
        )
        if others and not value.drop_streams:
            msg = (
                f"<mp4> stores one video track and nothing else; the file also "
                f"has {', '.join(others)} streams. Pass VideoFile(..., "
                "drop_streams=True) to store the video alone"
            )
            raise DataJointError(msg)
        stream = videos[0]
        index = stream.index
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
        in_band = _InBand(bytes(context.extradata or b""), (width, height), hint)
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
            if not value.transcode:
                in_band.check(packet)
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
    if value.fps is None:
        rate, retimed = _source_rate(order, durations, Fraction(time_base)), False
    else:
        rate = _frame_rate(value.fps)
        try:
            retimed = rate != _source_rate(order, durations, Fraction(time_base))
        except DataJointError:  # no rate of its own
            retimed = True
    if value.poster is not None:  # before the slow part, not after
        _poster_index(value.poster, len(pts))
    return _Probe(
        index=index,
        rate=rate,
        retimed=retimed,
        ranks=ranks,
        keyframes=keyframes,
        width=width,
        height=height,
        profile=profile,
        pix_fmt=pix_fmt,
    )


def _attached_picture(av: ModuleType, stream: Any) -> bool:
    """Whether ``stream`` is an attached picture, such as cover art."""
    flag = av.stream.Disposition.attached_pic
    return bool(stream.disposition & flag)


_SPS, _PPS = 7, 8  # NAL unit types: sequence and picture parameter sets


def _configuration_sets(extradata: bytes) -> list[bytes]:
    """The parameter sets in an ``avcC`` record, or none if it is not one."""
    sets: list[bytes] = []
    if len(extradata) < 7 or extradata[0] != 1:
        return sets
    pos = 5
    for mask in (0x1F, 0xFF):  # the SPS count has 5 bits, the PPS count 8
        if pos >= len(extradata):
            break
        count = extradata[pos] & mask
        pos += 1
        for _ in range(count):
            end = pos + 2 + int.from_bytes(extradata[pos : pos + 2], "big")
            sets.append(extradata[pos + 2 : end])
            pos = end
    return sets


def _set_id(nal: bytes) -> tuple[int, int]:
    """The NAL unit type of a parameter set, and its id among those of its type."""
    kind = nal[0] & 0x1F
    bits = _Bits(nal[1:])
    if kind == _SPS:
        bits.u(24)  # profile, constraint flags, level
    return kind, bits.exp_golomb()


@dataclass
class _InBand:
    """
    Refuses packets that change the stream in a way the stored file cannot show.

    The stored file has one sample entry, from the source's ``avcC``, and its
    metadata the size that gives. Parameter sets in the packets (sequence, SPS,
    and picture, PPS), or new decoder configuration in a packet's side data,
    can change them partway, as in a file joined from differently encoded
    parts. Two such changes are refused:

    - of the size, chroma format, or bit depth;
    - of any parameter set, if a later keyframe does not carry the new ones.
      A read that starts at that keyframe has only the ``avcC``'s sets, and
      decodes wrong pictures with them, often without an error.
    """

    extradata: bytes
    size: tuple[int, int]
    hint: str
    stored: dict[tuple[int, int], bytes] = field(init=False)  # in the avcC
    active: dict[tuple[int, int], bytes] = field(init=False)  # at this packet

    def __post_init__(self) -> None:
        try:
            sets = _configuration_sets(self.extradata)
            self.stored = {_set_id(nal): nal for nal in sets if nal}
        except Mp4FormatError as error:
            msg = f"<mp4> a parameter set in the video: {error}{self.hint}"
            raise DataJointError(msg) from error
        self.active = dict(self.stored)

    def check(self, packet: Any) -> None:
        """Take the next packet, in decode order, or raise."""
        if packet.has_sidedata("new_extradata"):
            new = bytes(packet.get_sidedata("new_extradata"))
            if new and new != self.extradata:
                msg = (
                    "<mp4> the video changes its decoder configuration "
                    f"partway{self.hint}"
                )
                raise DataJointError(msg)
        carried: dict[tuple[int, int], bytes] = {}
        for nal in self._parameter_sets(bytes(packet)):
            try:
                size = _parse_sps(nal) if nal[0] & 0x1F == _SPS else self.size
                carried[_set_id(nal)] = nal
            except Mp4FormatError as error:
                msg = f"<mp4> a parameter set in the video: {error}{self.hint}"
                raise DataJointError(msg) from error
            if size != self.size:
                msg = (
                    f"<mp4> the video changes size partway, from {self.size[1]} x "
                    f"{self.size[0]} to {size[1]} x {size[0]} (height x width)"
                    f"{self.hint}"
                )
                raise DataJointError(msg)
        self.active.update(carried)
        if packet.is_keyframe and self.active != {**self.stored, **carried}:
            msg = (
                "<mp4> the video changes its encoding parameters partway, and a "
                "later keyframe does not repeat them, so frames after it could "
                f"not be read without decoding from the start{self.hint}"
            )
            raise DataJointError(msg)

    def _parameter_sets(self, data: bytes) -> Iterator[bytes]:
        """The SPS and PPS NAL units in a packet's data."""
        # the avcC says how many bytes give each NAL unit's length
        known = len(self.extradata) > 4 and self.extradata[0] == 1
        length = (self.extradata[4] & 3) + 1 if known else 4
        pos = 0
        while pos + length < len(data):
            start = pos + length
            pos = start + int.from_bytes(data[pos:start], "big")
            if pos > len(data):
                return  # not length-prefixed NAL units; the decoder will say more
            if pos > start and data[start] & 0x1F in (_SPS, _PPS):
                yield data[start:pos]


def _source_rate(
    order: list[int], durations: list[int], time_base: Fraction
) -> Fraction:
    """
    The exact frame rate of evenly spaced timestamps, or raise.

    Timestamps rounded to a coarse time base, as Matroska's milliseconds are,
    are not evenly spaced; :func:`_rounded_rate` finds the rate they were
    rounded from.
    """
    steps = {b - a for a, b in itertools.pairwise(order)}
    if not steps:  # one frame: its duration says the rate
        steps = {durations[0]} if durations[0] > 0 else set()
    if len(steps) > 1:
        rounded = _rounded_rate(order, time_base)
        if rounded is not None:
            return rounded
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


# A frame lasts at least this many ticks for its timestamp's rounding to the
# tick to tell apart from a variable frame rate.
_MIN_TICKS_PER_FRAME = 8


def _rounded_rate(order: list[int], time_base: Fraction) -> Fraction | None:
    """
    The standard frame rate that timestamps were rounded from, or None.

    A container with a coarse time base rounds each timestamp to a tick: at
    29.97 fps, millisecond timestamps are 33 and 34 ms apart. This returns
    an integer rate, or an NTSC rate ``n * 1000/1001`` such as 30000/1001,
    for which every timestamp is less than one tick from ``first + i / rate``,
    when a frame lasts at least ``_MIN_TICKS_PER_FRAME`` ticks. Of several
    such rates, it returns the one nearest the mean rate.
    """
    count = len(order)
    span = order[-1] - order[0]
    if count < 3 or span < _MIN_TICKS_PER_FRAME * (count - 1):
        return None
    # The frame interval, in ticks, lies in (low, high): |d_i - i * P| < 1.
    offsets = list(enumerate(t - order[0] for t in order))[1:]
    low = max(Fraction(d - 1, i) for i, d in offsets)
    high = min(Fraction(d + 1, i) for i, d in offsets)
    if low >= high:
        return None
    slowest, fastest = 1 / (high * time_base), 1 / (low * time_base)
    candidates = [
        n * scale
        for scale in (Fraction(1), Fraction(1000, 1001))
        for n in range(
            math.floor(slowest / scale) + 1,
            min(math.ceil(fastest / scale), MAX_FPS + 2),
        )
    ]
    if not candidates:
        return None
    mean = (count - 1) / (span * time_base)
    return min(candidates, key=lambda rate: (abs(rate - mean), rate.denominator))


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
        stream = source.streams[probe.index]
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
        retimed=probe.retimed,
    )


def _longest_gop(keyframes: list[int], count: int) -> int:
    """The most frames from a keyframe to the next one, or to the end."""
    bounds = [*keyframes, count]
    return max(b - a for a, b in itertools.pairwise(bounds))


def _transcode(av: ModuleType, value: VideoFile, probe: _Probe, path: Path) -> _Written:
    """Decode the source and encode its frames as :class:`Video` frames are."""
    # plain ints: NumPy's do not serialize to JSON
    crf = DEFAULT_CRF if value.crf is None else int(value.crf)
    gop = DEFAULT_GOP if value.gop is None else int(value.gop)

    def images() -> Iterator[npt.NDArray[np.uint8]]:
        with _open_source(av, value.source) as source:
            for frame in source.decode(source.streams[probe.index]):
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
        retimed=probe.retimed,
    )
