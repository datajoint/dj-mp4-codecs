"""Reading frames back: seeking to keyframes and decoding."""

from __future__ import annotations

import io
import math
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np
from datajoint import DataJointError

from ._values import _av, _frame_rate

if TYPE_CHECKING:
    from typing import BinaryIO

    import numpy.typing as npt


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
    read decodes at most a keyframe interval of frames it does not return. It
    checks where the seek landed: if the keyframe found comes after ``start``,
    as can happen with B-frames, or frame ``start`` does not decode from it, as
    can happen with intra refresh, it seeks further back. Frames are placed by
    their presentation timestamps, so B-frames and long keyframe intervals
    read correctly.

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
    rate = Fraction(fps) if isinstance(fps, Fraction) else _frame_rate(fps)
    if isinstance(file, bytes):
        file = io.BytesIO(file)
    with av.open(file, "r") as container:
        stream = container.streams.video[0]
        images = _decode_range(container, stream, start, stop, rate, gray)
    if len(images) != stop - start:
        msg = (
            f"<mp4> decoded {len(images)} frames, expected {stop - start} "
            f"(frames {start}..{stop - 1}); the stored file may be truncated"
        )
        raise DataJointError(msg)
    return np.stack(images)


def _decode_range(
    container: Any, stream: Any, start: int, stop: int, rate: Fraction, gray: bool
) -> list[npt.NDArray[np.uint8]]:
    time_base = Fraction(stream.time_base)
    origin = stream.start_time or 0

    def index(pts: int) -> int:
        return round((pts - origin) * time_base * rate)

    target, back, first = start, 1, True
    while True:
        if start or not first:
            # before the first frame, the demuxer starts at the first frame
            container.seek(
                origin + math.floor(Fraction(target) / rate / time_base),
                stream=stream,
                backward=True,
                any_frame=False,
            )
        first = False
        keyframe: int | None = None
        found: dict[int, npt.NDArray[np.uint8]] = {}
        for packet in container.demux(stream):
            if keyframe is None:
                if packet.pts is None:
                    continue
                keyframe = index(packet.pts)
                if keyframe > start and target > 0:
                    break  # landed after `start`, as B-frames can make it: go back
            for frame in packet.decode():
                at = index(frame.pts)
                # frames shown before the keyframe (open GOPs) lack references
                if max(start, keyframe) <= at < stop:
                    found[at] = frame.to_ndarray(format="gray" if gray else "rgb24")
                if at >= stop - 1 and start in found:
                    return [found[i] for i in sorted(found)]
        # With intra refresh, a keyframe is only a point from which pictures
        # recover, so the first frames after it may not decode from it.
        if keyframe is None or start in found or target <= 0:
            return [found[i] for i in sorted(found)]
        target, back = min(target, keyframe) - back, 2 * back
