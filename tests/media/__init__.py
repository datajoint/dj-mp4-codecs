"""Synthetic movies and MP4 box tools shared by the tests."""

from __future__ import annotations

import io
import struct
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import numpy.typing as npt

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
) -> bytes:
    """
    An encoded synthetic movie, as bytes.

    ``pts`` gives each frame's timestamp in ``time_base`` units (default: one
    per frame at ``rate``), to make variable frame rates.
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
                stream.width, stream.height, stream.pix_fmt = width, height, pix_fmt
                stream.time_base = time_base or 1 / rate
                stream.codec_context.gop_size = gop
                if codec == "libx264":
                    stream.codec_context.max_b_frames = bframes
                    params = (
                        f"scenecut=0:keyint={gop}:min-keyint={gop}:bframes={bframes}"
                    )
                    if open_gop:
                        params += ":open-gop=1"
                    stream.options = {"x264-params": params}
                elif codec == "libx265":
                    stream.options = {"x265-params": "log-level=none"}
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


class MemoryBackend:
    """A storage backend holding files in memory."""

    def __init__(self, files: dict[str, bytes] | None = None) -> None:
        self.files = dict(files or {})
        self.reads = 0

    def get_buffer(self, path: str) -> bytes:
        self.reads += 1
        return self.files[path]

    def open(self, path: str, mode: str) -> io.BytesIO:
        assert mode == "rb"
        self.reads += 1
        return io.BytesIO(self.files[path])

    def put_buffer(self, data: bytes, path: str) -> None:
        self.files[path] = bytes(data)

    def put_file(self, local: str | Path, path: str) -> None:
        self.files[path] = Path(local).read_bytes()
