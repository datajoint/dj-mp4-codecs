"""Per-frame error of decoded frames against the frames that were encoded."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from datajoint import DataJointError

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = ["Quality", "quality"]


@dataclass(frozen=True)
class Quality:
    """
    How far decoded frames are from the original ones, frame by frame.

    Attributes
    ----------
    psnr : numpy.ndarray
        The peak signal-to-noise ratio of each frame, in dB, from the mean
        squared error over its pixels (and channels) with a peak of 255;
        ``inf`` for a frame decoded exactly.
    peak : numpy.ndarray
        The largest absolute difference of any pixel value in each frame,
        0 to 255.
    """

    psnr: npt.NDArray[np.float64]
    peak: npt.NDArray[np.int64]

    def summary(self) -> dict[str, float]:
        """
        The least, mean, and greatest per-frame PSNR and peak error.

        Returns
        -------
        dict
            ``psnr_min``, ``psnr_mean``, ``psnr_max`` (dB; the mean of the
            per-frame values, ``inf`` if any frame is exact), and ``peak_min``,
            ``peak_mean``, ``peak_max``.
        """
        return {
            "psnr_min": float(self.psnr.min()),
            "psnr_mean": float(self.psnr.mean()),
            "psnr_max": float(self.psnr.max()),
            "peak_min": float(self.peak.min()),
            "peak_mean": float(self.peak.mean()),
            "peak_max": float(self.peak.max()),
        }

    def __repr__(self) -> str:
        s = self.summary()
        return (
            f"Quality({len(self.psnr)} frames, "
            f"psnr min/mean/max {s['psnr_min']:.2f}/{s['psnr_mean']:.2f}/"
            f"{s['psnr_max']:.2f} dB, peak error min/mean/max "
            f"{s['peak_min']:.0f}/{s['peak_mean']:.1f}/{s['peak_max']:.0f})"
        )


def quality(original: Any, decoded: Any) -> Quality:
    """
    Compare decoded frames to the original ones, frame by frame.

    Both are arrays of the same shape, frames first: (frames, height, width)
    or (frames, height, width, 3), of ``uint8`` values. Pure NumPy; it does
    not need PyAV.

    Returns
    -------
    Quality
        Per-frame PSNR and peak absolute error.

    Raises
    ------
    DataJointError
        If the shapes differ, or the arrays are not ``uint8`` frames.
    """
    a, b = np.asarray(original), np.asarray(decoded)
    if a.shape != b.shape:
        msg = f"<mp4> cannot compare frames of shape {a.shape} with {b.shape}"
        raise DataJointError(msg)
    if (
        a.dtype != np.uint8
        or b.dtype != np.uint8
        or not (a.ndim == 3 or (a.ndim == 4 and a.shape[3] == 3))
        or not a.size
    ):
        msg = (
            "<mp4> compares uint8 frames of shape (frames, height, width[, 3]), "
            f"got {a.dtype} and {b.dtype} of shape {a.shape}"
        )
        raise DataJointError(msg)
    error = (a.astype(np.int16) - b.astype(np.int16)).reshape(len(a), -1)
    mse = np.mean(error.astype(np.float64) ** 2, axis=1)
    with np.errstate(divide="ignore"):
        psnr = 10 * np.log10(255.0**2 / mse)
    peak = np.abs(error).max(axis=1).astype(np.int64)
    return Quality(psnr=psnr, peak=peak)
