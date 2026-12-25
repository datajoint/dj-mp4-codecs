"""The poster image: a PNG file written as strictly as ``<png@>`` writes them."""

from __future__ import annotations

import struct
import zlib
from typing import TYPE_CHECKING

import numpy as np
from datajoint import DataJointError

if TYPE_CHECKING:
    import numpy.typing as npt

_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_COLOR_TYPES = {1: 0, 3: 2}  # channels -> PNG color type: gray, RGB
_UP = 2  # PNG filter type "Up", written on every row


def _chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(kind + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def encode_png(image: npt.NDArray[np.uint8]) -> bytes:
    """
    Encode a ``uint8`` gray (height, width) or RGB (height, width, 3) image as PNG.

    The file holds the signature, ``IHDR``, one ``IDAT``, and ``IEND``, and no
    other chunk; 8 bits per sample, not interlaced, every row filtered with
    "Up". These are the files ``<png@>`` writes for such images.
    """
    if image.dtype != np.uint8 or not (
        image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)
    ):
        msg = f"<mp4> poster needs a uint8 gray or RGB image, got {image.dtype} {image.shape}"
        raise DataJointError(msg)
    height, width = image.shape[:2]
    channels = 1 if image.ndim == 2 else 3
    rows = np.ascontiguousarray(image).reshape(height, width * channels)
    filtered = rows.copy()
    filtered[1:] -= rows[:-1]  # Up: each byte minus the byte above it, modulo 256
    raw = np.hstack([np.full((height, 1), _UP, np.uint8), filtered])
    header = struct.pack(">IIBBBBB", width, height, 8, _COLOR_TYPES[channels], 0, 0, 0)
    return (
        _SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(raw.tobytes(), 6))
        + _chunk(b"IEND", b"")
    )


def decode_png(data: bytes) -> npt.NDArray[np.uint8]:
    """
    Decode a PNG file written by :func:`encode_png`.

    Raises
    ------
    DataJointError
        If ``data`` is not such a file.
    """
    try:
        return _decode_png(data)
    except (ValueError, KeyError, struct.error, zlib.error) as error:
        msg = f"<mp4> poster is not a PNG file the codec writes: {error}"
        raise DataJointError(msg) from error


def _decode_png(data: bytes) -> npt.NDArray[np.uint8]:
    """Decode a PNG file written by :func:`encode_png`, or raise ``ValueError``."""
    pos = len(_SIGNATURE)
    if data[:pos] != _SIGNATURE:
        msg = "not a PNG file"
        raise ValueError(msg)
    chunks = []
    while pos < len(data):
        (length,) = struct.unpack_from(">I", data, pos)
        kind = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack_from(">I", data, pos + 8 + length)
        if zlib.crc32(kind + body) & 0xFFFFFFFF != crc:
            msg = f"bad CRC in chunk {kind!r}"
            raise ValueError(msg)
        chunks.append((kind, body))
        pos += 12 + length
    kinds = [kind for kind, _ in chunks]
    if kinds != [b"IHDR", b"IDAT", b"IEND"]:
        msg = f"chunks {kinds}, not IHDR, IDAT, IEND"
        raise ValueError(msg)
    width, height, depth, color, *rest = struct.unpack(">IIBBBBB", chunks[0][1])
    channels = {v: k for k, v in _COLOR_TYPES.items()}[color]
    if depth != 8 or any(rest):
        msg = "not an 8-bit, non-interlaced image"
        raise ValueError(msg)
    stream = np.frombuffer(zlib.decompress(chunks[1][1]), np.uint8)
    raw = stream.reshape(height, 1 + width * channels)
    if not (raw[:, 0] == _UP).all():
        msg = "rows not filtered with Up"
        raise ValueError(msg)
    rows = np.cumsum(raw[:, 1:], axis=0, dtype=np.uint8)
    shape = (height, width) if channels == 1 else (height, width, 3)
    image: npt.NDArray[np.uint8] = rows.reshape(shape)
    return image
