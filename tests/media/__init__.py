"""Synthetic movies and MP4 box tools shared by the tests."""

from __future__ import annotations

import dataclasses
import io
import os
import struct
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import numpy.typing as npt
import pytest

# A minimal ISO base media file (MP4) box reader

CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf"}


def boxes(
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


def tree(data: bytes) -> dict[bytes, list[Any]]:
    """Boxes by type; container boxes hold their children the same way."""
    result: dict[bytes, list[Any]] = {}
    for kind, body in boxes(data):
        result.setdefault(kind, []).append(tree(body) if kind in CONTAINERS else body)
    return result


def stbl(mp4: bytes) -> dict[bytes, list[Any]]:
    (moov,) = tree(mp4)[b"moov"]
    (trak,) = moov[b"trak"]
    (mdia,) = trak[b"mdia"]
    (minf,) = mdia[b"minf"]
    (table,) = minf[b"stbl"]
    return table  # type: ignore[no-any-return]


def full_box_table(body: bytes, fields: int) -> list[tuple[int, ...]]:
    """Entries of a full box that holds a count and then `fields` 32-bit ints per entry."""
    (count,) = struct.unpack(">I", body[4:8])
    flat = struct.unpack(f">{count * fields}I", body[8 : 8 + 4 * count * fields])
    return [flat[i : i + fields] for i in range(0, len(flat), fields)]


def moov_end(mp4: bytes) -> int:
    """The offset one past the end of the moov box."""
    pos = 0
    for kind, body in boxes(mp4):
        pos += len(body) + 8
        if kind == b"moov":
            return pos
    raise AssertionError


# Synthetic frames and movies


def pattern(
    count: int, height: int, width: int, *, gray: bool = False
) -> npt.NDArray[np.uint8]:
    """Smooth waves that move a little each frame, so every frame differs."""
    y, x = np.mgrid[:height, :width]
    t = np.arange(count)[:, None, None]
    phase = (x[None] / width + y[None] / height) * np.pi + t / 10
    base = 128 + 100 * np.sin(phase)
    if not gray:
        channels = [base, 128 + 100 * np.cos(phase), 128 + 60 * np.sin(2 * phase)]
        base = np.stack(channels, axis=-1)
    frames: npt.NDArray[np.uint8] = np.rint(base).astype(np.uint8)
    return frames


def psnr(a: npt.NDArray[Any], b: npt.NDArray[Any]) -> float:
    error = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return float("inf") if error == 0 else float(10 * np.log10(255**2 / error))


def movie(
    count: int = 24,
    height: int = 32,
    width: int = 48,
    *,
    rate: Fraction | int = 30,
    codec: str = "libx264",
    pix_fmt: str = "yuv420p",
    gop: int = 12,
    bframes: int = 0,
    open_gop: bool = False,
    fmt: str = "mp4",
    faststart: bool = True,
    audio: bool = False,
    audio_only: bool = False,
    videos: int = 1,
    pts: list[int] | None = None,
    time_base: Fraction | None = None,
    timescale: int | None = None,
    x264: str = "",
) -> bytes:
    """
    An encoded synthetic movie, as bytes.

    ``pts`` gives each frame's timestamp in ``time_base`` units (default: one
    per frame at ``rate``), to make variable frame rates. ``x264`` adds
    parameters for the encoder.
    """
    rate = Fraction(rate)
    frames = pattern(count, height, width)
    options = {"movflags": "+faststart"} if faststart else {}
    if timescale:
        options["video_track_timescale"] = str(timescale)
    # faststart rereads the file by name, so write a real file
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"movie.{fmt}"
        container: Any
        with av.open(str(path), "w", format=fmt, options=options) as container:
            streams: list[Any] = []
            for _ in range(0 if audio_only else videos):
                stream = container.add_stream(codec, rate=rate)
                stream.time_base = time_base or 1 / rate
                # on the codec context, not the stream: PyAV 19 deprecates that
                context = stream.codec_context
                context.width, context.height, context.pix_fmt = width, height, pix_fmt
                context.gop_size = gop
                if codec == "libx264":
                    context.max_b_frames = bframes
                    params = (
                        f"scenecut=0:keyint={gop}:min-keyint={gop}:bframes={bframes}"
                    )
                    if bframes:
                        # x264 picks no B-frames for these smooth frames on
                        # its own; b-adapt=0 makes it use them all
                        params += ":b-adapt=0"
                    if open_gop:
                        params += ":open-gop=1"
                    if x264:
                        params += f":{x264}"
                    context.options = {"x264-params": params}
                elif codec == "libx265":
                    context.options = {"x265-params": "log-level=none"}
                streams.append(stream)
            sound: Any = (
                container.add_stream("aac", rate=48000) if audio or audio_only else None
            )
            for i, image in enumerate(frames if streams else []):
                frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                frame = frame.reformat(format=pix_fmt)
                for stream in streams:
                    frame.pts = i if pts is None else pts[i]
                    container.mux(stream.encode(frame))
            for stream in streams:
                container.mux(stream.encode())
            if sound is not None:
                samples = np.zeros((1, 1024 * 8), np.float32)
                chunk = av.AudioFrame.from_ndarray(
                    samples, format="fltp", layout="mono"
                )
                chunk.sample_rate = 48000
                chunk.pts = 0
                container.mux(sound.encode(chunk))
                container.mux(sound.encode())
        return path.read_bytes()


def bt709_patch(rgb: tuple[int, int, int]) -> bytes:
    """
    A movie of one flat color in BT.709 limited range, tagged as such.

    The samples come from the standard's equations, not from FFmpeg's scaler.
    """
    r, g, b = (v / 255 for v in rgb)
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb, cr = (b - luma) / 1.8556, (r - luma) / 1.5748
    planes = np.zeros((48, 48), np.uint8)  # yuv420p of 32 x 48, planes stacked
    planes[:32] = round(16 + 219 * luma)
    planes[32:40] = round(128 + 224 * cb)
    planes[40:] = round(128 + 224 * cr)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "patch.mp4"
        container: Any
        with av.open(str(path), "w", format="mp4") as container:
            stream = container.add_stream("libx264", rate=30)
            context = stream.codec_context
            context.width, context.height, context.pix_fmt = 48, 32, "yuv420p"
            context.options = {
                "crf": "1",
                "x264-params": "colorprim=bt709:transfer=bt709:colormatrix=bt709",
            }
            for i in range(3):
                frame = av.VideoFrame.from_ndarray(planes, format="yuv420p")
                frame.pts = i
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        return path.read_bytes()


def with_cover_art(source: bytes) -> bytes:
    """An MP4 movie with a PNG attached picture (cover art) added."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cover.mp4"
        container: Any
        with (
            av.open(io.BytesIO(source), "r") as original,
            av.open(str(path), "w", format="mp4") as container,
        ):
            stream = original.streams.video[0]
            target = container.add_stream_from_template(stream)
            picture = container.add_stream("png")
            context = picture.codec_context
            context.width, context.height, context.pix_fmt = 16, 16, "rgb24"
            # an int: PyAV before 18 refuses the flag itself
            picture.disposition = av.stream.Disposition.attached_pic.value
            for packet in original.demux(stream):
                if packet.dts is None:
                    continue
                packet.stream = target
                container.mux(packet)
            image = av.VideoFrame.from_ndarray(pattern(1, 16, 16)[0], format="rgb24")
            container.mux(picture.encode(image))
            container.mux(picture.encode())
        return path.read_bytes()


def hide_first_frames(mp4: bytes, count: int) -> bytes:
    """``mp4`` with its edit list starting ``count`` frames in, hiding them."""
    at = mp4.index(b"elst") + 4
    version, entries = struct.unpack(">B3xI", mp4[at : at + 8])
    assert (version, entries) == (0, 1)
    (media_time,) = struct.unpack(">i", mp4[at + 12 : at + 16])
    with av.open(io.BytesIO(mp4)) as container:
        stream = container.streams.video[0]
        assert stream.time_base is not None
        assert stream.average_rate is not None
        ticks = count / (stream.average_rate * stream.time_base)
    shifted = struct.pack(">i", media_time + int(ticks))
    return mp4[: at + 12] + shifted + mp4[at + 16 :]


def joined(*parts: bytes) -> bytes:
    """
    MPEG-TS movies joined end to end and copied into an MP4 file, as bytes.

    The parts' parameter sets stay in their packets, so a part encoded at
    another size changes the picture size partway.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "joined.mp4"
        container: Any
        with (
            av.open(io.BytesIO(b"".join(parts)), "r", format="mpegts") as source,
            av.open(str(path), "w", format="mp4") as container,
        ):
            stream = source.streams.video[0]
            target = container.add_stream_from_template(stream)
            for packet in source.demux(stream):
                if packet.dts is None:
                    continue
                packet.stream = target
                container.mux(packet)
        return path.read_bytes()


def without_late_parameter_sets(mp4: bytes, keep: int) -> bytes:
    """``mp4`` without the parameter sets in its packets, but for packet ``keep``'s."""

    def strip(data: bytes) -> bytes:
        out, pos = b"", 0
        while pos < len(data):
            end = pos + 4 + int.from_bytes(data[pos : pos + 4], "big")
            if data[pos + 4] & 0x1F not in (7, 8):
                out += data[pos:end]
            pos = end
        return out

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "stripped.mp4"
        container: Any
        with (
            av.open(io.BytesIO(mp4), "r") as source,
            av.open(str(path), "w", format="mp4") as container,
        ):
            stream = source.streams.video[0]
            target = container.add_stream_from_template(stream)
            index = 0
            for original in source.demux(stream):
                if original.dts is None:
                    continue
                packet: Any = original
                if index != keep:
                    packet = av.Packet(strip(bytes(original)))
                    packet.pts, packet.dts = original.pts, original.dts
                    packet.duration = original.duration
                    packet.time_base = original.time_base
                    packet.is_keyframe = original.is_keyframe
                packet.stream = target
                container.mux(packet)
                index += 1
        return path.read_bytes()


def decode_all(data: bytes) -> npt.NDArray[np.uint8]:
    """Every frame of the first video stream, in display order, as RGB."""
    container: Any
    with av.open(io.BytesIO(data)) as container:
        frames: npt.NDArray[np.uint8] = np.stack(
            [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        )
    return frames


def packets(data: bytes) -> list[bytes]:
    """The payload of each video packet, in decode order."""
    container: Any
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        return [bytes(p) for p in container.demux(stream) if p.size]


def unchecked(cls: type[Any], *args: Any, **fields: Any) -> Any:
    """
    An instance of the dataclass ``cls`` built without running its checks.

    ``Video`` and ``VideoFile`` refuse bad values at construction; this makes
    one that holds them anyway, to test that the codec's own checks refuse it.
    """
    value = object.__new__(cls)
    names = [f.name for f in dataclasses.fields(cls)]
    given = dict(zip(names, args, strict=False)) | fields
    for f in dataclasses.fields(cls):
        if f.name in given:
            item = given[f.name]
        elif f.default is not dataclasses.MISSING:
            item = f.default
        else:
            continue
        object.__setattr__(value, f.name, item)
    return value


def frame_types(data: bytes) -> list[str]:
    """The picture type of each decoded frame, in display order: I, P, or B."""
    container: Any
    with av.open(io.BytesIO(data)) as container:
        kinds = av.video.frame.PictureType
        return [kinds(int(f.pict_type)).name for f in container.decode(video=0)]


def b_frames(data: bytes) -> int:
    """The number of B-frames in the first video stream."""
    return frame_types(data).count("B")


def decode_gray(data: bytes) -> npt.NDArray[np.uint8]:
    """Every frame of the first video stream, in display order, as luma."""
    container: Any
    with av.open(io.BytesIO(data)) as container:
        frames: npt.NDArray[np.uint8] = np.stack(
            [f.to_ndarray(format="gray") for f in container.decode(video=0)]
        )
    return frames


class MemoryBackend:
    """A storage backend holding files in memory."""

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.files = dict(files or {})
        self.reads = 0
        self.sizes = 0

    def get_buffer(self, path: str) -> bytes:
        self.reads += 1
        return self.files[path]

    def open(self, path: str, mode: str) -> io.BytesIO:
        assert mode == "rb"
        self.reads += 1
        return io.BytesIO(self.files[path])

    def size(self, path: str) -> int:
        self.sizes += 1
        return len(self.files[path])

    def put_buffer(self, data: bytes, path: str) -> None:
        self.files[path] = bytes(data)

    def put_file(self, local: str | Path, path: str) -> None:
        self.files[path] = Path(local).read_bytes()


def _hevc_in_subprocess() -> bytes:
    """The HEVC test movie, made in a subprocess. PyAV's bundled libx265 aborts
    the interpreter on some platforms (seen on CI runners), which no
    try/except can catch; there this returns empty bytes and the HEVC cases
    skip."""
    root = str(Path(__file__).resolve().parents[2])
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from tests.media import movie; "
        "sys.stdout.buffer.write(movie(codec='libx265'))"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", code, root],
            capture_output=True,
            timeout=300,
            check=False,
            env={**os.environ, "DJ_MP4_TESTS_NO_HEVC": "1"},
        )
    except (OSError, subprocess.TimeoutExpired):
        return b""
    return result.stdout if result.returncode == 0 else b""


_HEVC = b"" if os.environ.get("DJ_MP4_TESTS_NO_HEVC") else _hevc_in_subprocess()
X265 = bool(_HEVC)
needs_x265 = pytest.mark.skipif(
    not X265, reason="PyAV's libx265 does not run on this platform"
)


def hevc_movie() -> bytes:
    """An HEVC movie, or empty bytes where libx265 does not run (its tests skip)."""
    return _HEVC
