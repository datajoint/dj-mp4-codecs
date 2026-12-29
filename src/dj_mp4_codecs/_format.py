"""Check the leading bytes of an MP4 file against the codec's output format."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

from datajoint import DataJointError

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["Mp4FormatError", "Mp4IncompleteError", "check_mp4"]


class Mp4FormatError(DataJointError, ValueError):  # type: ignore[misc]
    """
    An MP4 file, or the leading bytes of one, breaks the codec's output format.

    The message names the invariant that does not hold. It is a ``ValueError``
    and a ``DataJointError``, so either ``except`` clause catches it.
    """


class Mp4IncompleteError(Mp4FormatError):
    """
    The bytes end before the ``moov`` box does, so the format cannot be decided.

    Nothing seen so far breaks the format. Call :func:`check_mp4` again with
    more of the file: at least :attr:`needed` bytes when that is known.

    Attributes
    ----------
    needed : int or None
        The length of the prefix that holds every box up to the end of ``moov``,
        if the bytes seen so far say it; otherwise the least length that could
        say more.
    """

    def __init__(self, message: str, needed: int | None = None) -> None:
        super().__init__(message)
        self.needed = needed


# Boxes that may lie between ftyp and moov: padding only.
_PADDING = frozenset({b"free", b"skip", b"wide"})
# Sample entries of other codecs, to name them in the error.
_OTHER_CODECS = {
    b"hvc1": "HEVC (H.265)",
    b"hev1": "HEVC (H.265)",
    b"av01": "AV1",
    b"vp09": "VP9",
    b"vp08": "VP8",
    b"mp4v": "MPEG-4 Part 2",
    b"mjpa": "Motion JPEG",
    b"jpeg": "Motion JPEG",
    b"apch": "ProRes",
    b"apcn": "ProRes",
    b"avc3": "H.264 with parameter sets in the stream (avc3)",
}
# H.264 profile_idc values whose SPS carries chroma format and bit depth.
_HIGH_PROFILES = frozenset(
    {100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135}
)
_VISUAL_SAMPLE_ENTRY = 78  # bytes before a visual sample entry's child boxes


def _name(kind: bytes) -> str:
    return repr(kind.decode("latin-1"))


def _fail(invariant: str, detail: str) -> Mp4FormatError:
    return Mp4FormatError(f"not a strict <mp4> file: {invariant}: {detail}")


@dataclass(frozen=True)
class _Box:
    kind: bytes
    start: int  # first byte of the body
    end: int  # one past the last byte of the box


def _children(data: bytes, start: int, end: int, parent: str) -> list[_Box]:
    """The boxes in ``data[start:end]``, which must hold whole boxes and nothing else."""
    boxes = []
    pos = start
    while pos < end:
        if end - pos < 8:
            raise _fail("well-formed boxes", f"{end - pos} stray bytes in {parent}")
        size, kind = struct.unpack_from(">I4s", data, pos)
        header = 8
        if size == 1:
            if end - pos < 16:
                raise _fail(
                    "well-formed boxes", f"box {_name(kind)} in {parent} is cut off"
                )
            (size,) = struct.unpack_from(">Q", data, pos + 8)
            header = 16
        if size < header or pos + size > end:
            raise _fail(
                "well-formed boxes",
                f"box {_name(kind)} in {parent} has size {size}, which does not fit",
            )
        boxes.append(_Box(kind, pos + header, pos + size))
        pos += size
    return boxes


def _one(boxes: list[_Box], kind: bytes, parent: str, invariant: str) -> _Box:
    found = [b for b in boxes if b.kind == kind]
    if len(found) != 1:
        raise _fail(
            invariant, f"{parent} holds {len(found)} {_name(kind)} boxes, not 1"
        )
    return found[0]


def check_mp4(head: bytes | bytearray | memoryview) -> None:
    """
    Check that an MP4 file is in the format the ``<mp4@>`` codec writes.

    Reads only the leading boxes, so ``head`` may be a prefix of the file, as
    long as it reaches the end of the ``moov`` box: with the codec's files that
    is a few kilobytes plus about 12 bytes per frame. It checks:

    - the file starts with an ``ftyp`` box, major brand ``isom``, compatible
      with ``avc1``;
    - ``moov`` comes before ``mdat`` (fast start), with only padding boxes
      (``free``, ``skip``, ``wide``) between ``ftyp`` and ``moov``;
    - ``moov`` holds exactly one track and is not fragmented;
    - the track is video (``hdlr`` handler ``vide``), so there is no audio or
      other track;
    - its one sample entry is ``avc1`` (H.264), with an ``avcC`` box whose
      sequence parameter set says 4:2:0 chroma (``chroma_format_idc`` 1) and
      8 bits per sample, the pixel layout of ``yuv420p``;
    - the picture width and height, from the sample entry and from the SPS
      (after cropping), agree, are not zero, and are even;
    - the ``stts`` box has one entry: a constant frame rate.

    It does not decode frames, and does not look past ``moov``: it cannot
    tell that there is exactly one ``mdat``, and it does not read the edit
    list (``edts``) or the parameter sets repeated in the packets.

    Parameters
    ----------
    head : bytes, bytearray, or memoryview
        The file, or its first bytes. Any bytes-like object is accepted.

    Raises
    ------
    Mp4IncompleteError
        If ``head`` ends before ``moov`` does and nothing before that breaks
        the format: read more of the file (``error.needed`` bytes, if set) and
        call again. A truncated file raises it too.
    Mp4FormatError
        Naming the first invariant that does not hold. ``Mp4IncompleteError``
        is a subclass, so catch it first. No other exception is raised for
        any content of ``head``.
    TypeError
        If ``head`` is not bytes-like.
    """
    try:
        data = bytes(memoryview(head))
    except TypeError:
        msg = f"check_mp4 needs bytes, got {type(head).__name__}"
        raise TypeError(msg) from None
    moov, brands = _find_moov(data)
    try:
        _check_moov(data, moov)
        if b"avc1" not in brands:
            # checked last, so that a file of another codec says which
            raise _fail(
                "file type first",
                f"compatible brands {sorted(b.decode('latin-1') for b in brands)} "
                "do not include 'avc1'",
            )
    except (IndexError, struct.error, ValueError) as error:  # pragma: no cover
        if isinstance(error, Mp4FormatError):
            raise
        # every read is bounds-checked; this is a last line of defense
        raise _fail("well-formed boxes", str(error)) from error


# How many leading bytes _check_leading reads first, and how many reads it makes
# at most: each reads at least twice as much as the one before.
_FIRST_READ = 1 << 16
_MAX_READS = 8


def _check_leading(read: Callable[[int], bytes], size: int | None = None) -> None:
    """
    Run :func:`check_mp4` on as many leading bytes of a file as it needs.

    ``read(n)`` returns the first ``n`` bytes of the file, or all of them if
    it is shorter. Reads 64 KiB first, then up to the end of ``moov`` once
    :attr:`Mp4IncompleteError.needed` gives it: two reads at most for files
    whose ``moov`` header lies in the first 64 KiB, as in every file the codec
    writes. Raises ``Mp4IncompleteError`` if the file ends before ``moov``
    does, or after ``_MAX_READS`` reads.

    ``size``, the file's length if known, bounds the reads: a file whose boxes
    claim to run past its end raises ``Mp4IncompleteError`` without reading more.
    """
    length = _FIRST_READ
    for _ in range(_MAX_READS):
        head = read(length if size is None else min(length, size))
        try:
            check_mp4(head)
        except Mp4IncompleteError as error:
            if len(head) < length or error.needed is None:
                raise  # the file ends before moov does
            if size is not None and error.needed > size:
                msg = (
                    f"the file ends at {size} bytes, before its boxes up to the "
                    f"end of moov do ({error.needed} bytes)"
                )
                raise Mp4IncompleteError(msg, needed=error.needed) from None
            length = max(error.needed, 2 * length)
        else:
            return
    msg = f"no complete moov box in the first {length} bytes"
    raise Mp4IncompleteError(msg, needed=length)


def _find_moov(data: bytes) -> tuple[_Box, set[bytes]]:
    """Walk the top-level boxes up to a complete ``moov``; return it and the brands."""
    pos = 0
    brands: set[bytes] = set()
    total = len(data)
    while True:
        if total < pos + 8:
            msg = f"the bytes end at {total}, before the moov box"
            raise Mp4IncompleteError(msg, needed=pos + 8)
        size, kind = struct.unpack_from(">I4s", data, pos)
        header = 8
        if size == 1:
            if total < pos + 16:
                msg = f"the bytes end at {total}, inside a box header"
                raise Mp4IncompleteError(msg, needed=pos + 16)
            (size,) = struct.unpack_from(">Q", data, pos + 8)
            header = 16
        if pos == 0 and kind != b"ftyp":
            raise _fail(
                "file type first", f"the first box is {_name(kind)}, not 'ftyp'"
            )
        if kind == b"mdat":
            raise _fail("fast start", "mdat comes before moov")
        if size == 0:
            raise _fail(
                "well-formed boxes",
                f"top-level box {_name(kind)} runs to the end of the file",
            )
        if size < header:
            raise _fail("well-formed boxes", f"box {_name(kind)} has size {size}")
        end = pos + size
        if kind == b"ftyp":
            if pos != 0:
                raise _fail("file type first", "a second ftyp box")
            if total < end:
                msg = f"the bytes end at {total}, inside the ftyp box"
                raise Mp4IncompleteError(msg, needed=end)
            brands = _check_ftyp(data[pos + header : end])
        elif kind == b"moov":
            if total < end:
                msg = (
                    f"the bytes end at {total}, inside the moov box, which ends "
                    f"at {end}"
                )
                raise Mp4IncompleteError(msg, needed=end)
            return _Box(kind, pos + header, end), brands
        elif kind not in _PADDING:
            raise _fail(
                "fast start",
                f"box {_name(kind)} lies between ftyp and moov; only padding may",
            )
        pos = end


def _check_ftyp(body: bytes) -> set[bytes]:
    """Check the major brand; return the compatible brands."""
    if len(body) < 8 or len(body) % 4:
        raise _fail("file type first", f"the ftyp box has {len(body)} bytes")
    if body[:4] != b"isom":
        raise _fail("file type first", f"major brand {_name(body[:4])}, not 'isom'")
    return {body[i : i + 4] for i in range(8, len(body), 4)}


def _check_moov(data: bytes, moov: _Box) -> None:
    boxes = _children(data, moov.start, moov.end, "moov")
    if any(b.kind == b"mvex" for b in boxes):
        raise _fail("one video track", "the file is fragmented (moov holds mvex)")
    traks = [b for b in boxes if b.kind == b"trak"]
    if len(traks) != 1:
        raise _fail("one video track", f"moov holds {len(traks)} tracks, not 1")
    trak = _children(data, traks[0].start, traks[0].end, "trak")
    mdia_box = _one(trak, b"mdia", "trak", "one video track")
    mdia = _children(data, mdia_box.start, mdia_box.end, "mdia")
    hdlr = _one(mdia, b"hdlr", "mdia", "one video track")
    if hdlr.end - hdlr.start < 12:
        raise _fail("one video track", "the hdlr box is too short")
    handler = data[hdlr.start + 8 : hdlr.start + 12]
    if handler != b"vide":
        raise _fail(
            "one video track", f"the track's handler is {_name(handler)}, not 'vide'"
        )
    minf_box = _one(mdia, b"minf", "mdia", "one video track")
    minf = _children(data, minf_box.start, minf_box.end, "minf")
    stbl_box = _one(minf, b"stbl", "minf", "one video track")
    stbl = _children(data, stbl_box.start, stbl_box.end, "stbl")
    width, height = _check_stsd(data, _one(stbl, b"stsd", "stbl", "H.264"))
    _check_dimensions(width, height, "the avc1 sample entry")
    _check_stts(data, _one(stbl, b"stts", "stbl", "constant frame rate"))


def _check_stsd(data: bytes, stsd: _Box) -> tuple[int, int]:
    """Check the one ``avc1`` sample entry; return its width and height."""
    if stsd.end - stsd.start < 8:
        raise _fail("H.264", "the stsd box is too short")
    (count,) = struct.unpack_from(">I", data, stsd.start + 4)
    entries = _children(data, stsd.start + 8, stsd.end, "stsd")
    if count != 1 or len(entries) != 1:
        raise _fail("H.264", f"stsd holds {len(entries)} sample entries, not 1")
    entry = entries[0]
    if entry.kind != b"avc1":
        codec = _OTHER_CODECS.get(entry.kind, "not H.264")
        raise _fail("H.264", f"the sample entry is {_name(entry.kind)}: {codec}")
    if entry.end - entry.start < _VISUAL_SAMPLE_ENTRY:
        raise _fail("H.264", "the avc1 sample entry is too short")
    width, height = struct.unpack_from(">HH", data, entry.start + 24)
    children = _children(data, entry.start + _VISUAL_SAMPLE_ENTRY, entry.end, "avc1")
    avcc = _one(children, b"avcC", "avc1", "H.264")
    sps_width, sps_height = _check_avcc(data[avcc.start : avcc.end])
    if (sps_width, sps_height) != (width, height):
        raise _fail(
            "even height and width",
            f"the SPS says {sps_width} x {sps_height}, the sample entry "
            f"{width} x {height}",
        )
    return width, height


def _check_avcc(avcc: bytes) -> tuple[int, int]:
    """Check the decoder configuration; return the picture size its SPS gives."""
    if len(avcc) < 8 or avcc[0] != 1:
        raise _fail("H.264", "the avcC box is not configuration version 1")
    if avcc[5] & 0x1F < 1:
        raise _fail("H.264", "the avcC box holds no sequence parameter set")
    (length,) = struct.unpack_from(">H", avcc, 6)
    if length < 4 or 8 + length > len(avcc):
        raise _fail("H.264", "the avcC box's sequence parameter set is cut off")
    sps = avcc[8 : 8 + length]
    if sps[0] & 0x1F != 7:
        raise _fail("H.264", "the avcC box's first parameter set is not an SPS")
    if sps[1] != avcc[1]:
        raise _fail(
            "H.264",
            f"the avcC box says profile {avcc[1]}, its SPS profile {sps[1]}",
        )
    return _parse_sps(sps)


class _Bits:
    """An H.264 RBSP bit reader that raises ``Mp4FormatError`` when it runs out."""

    def __init__(self, nal: bytes) -> None:
        # drop the emulation prevention bytes: 00 00 03 -> 00 00
        rbsp = bytearray()
        zeros = 0
        for byte in nal:
            if zeros >= 2 and byte == 3:
                zeros = 0
                continue
            rbsp.append(byte)
            zeros = zeros + 1 if byte == 0 else 0
        self.data = bytes(rbsp)
        self.pos = 0

    def u(self, bits: int) -> int:
        if self.pos + bits > 8 * len(self.data):
            raise _fail("H.264", "the sequence parameter set ends early")
        value = 0
        for _ in range(bits):
            byte = self.data[self.pos >> 3]
            value = (value << 1) | ((byte >> (7 - (self.pos & 7))) & 1)
            self.pos += 1
        return value

    def exp_golomb(self) -> int:
        zeros = 0
        while self.u(1) == 0:
            zeros += 1
            if zeros > 31:
                raise _fail("H.264", "the sequence parameter set is malformed")
        return (1 << zeros) - 1 + self.u(zeros)

    def signed_exp_golomb(self) -> int:
        code = self.exp_golomb()
        return (code + 1) // 2 if code % 2 else -(code // 2)


def _parse_sps(sps: bytes) -> tuple[int, int]:
    """Check chroma format and bit depth; return the cropped picture size."""
    bits = _Bits(sps[1:])  # after the NAL header
    profile = bits.u(8)
    bits.u(16)  # constraint flags, level
    bits.exp_golomb()  # seq_parameter_set_id
    chroma, luma_depth, chroma_depth = 1, 8, 8
    if profile in _HIGH_PROFILES:
        chroma = bits.exp_golomb()
        if chroma == 3:
            bits.u(1)  # separate_colour_plane_flag
        luma_depth = bits.exp_golomb() + 8
        chroma_depth = bits.exp_golomb() + 8
        bits.u(1)  # qpprime_y_zero_transform_bypass_flag
        if bits.u(1):  # seq_scaling_matrix_present_flag
            for i in range(12 if chroma == 3 else 8):
                if bits.u(1):
                    _skip_scaling_list(bits, 16 if i < 6 else 64)
    if chroma != 1:
        names = {0: "monochrome (4:0:0)", 2: "4:2:2", 3: "4:4:4"}
        raise _fail(
            "4:2:0, 8 bits",
            f"chroma_format_idc is {chroma}, {names.get(chroma, 'invalid')}, not 1 (4:2:0)",
        )
    if (luma_depth, chroma_depth) != (8, 8):
        raise _fail(
            "4:2:0, 8 bits",
            f"{luma_depth}-bit luma and {chroma_depth}-bit chroma, not 8-bit",
        )
    bits.exp_golomb()  # log2_max_frame_num_minus4
    order = bits.exp_golomb()  # pic_order_cnt_type
    if order == 0:
        bits.exp_golomb()
    elif order == 1:
        bits.u(1)
        bits.signed_exp_golomb()
        bits.signed_exp_golomb()
        cycle = bits.exp_golomb()
        if cycle > 255:
            raise _fail("H.264", "the sequence parameter set is malformed")
        for _ in range(cycle):
            bits.signed_exp_golomb()
    elif order != 2:
        raise _fail("H.264", "the sequence parameter set is malformed")
    bits.exp_golomb()  # max_num_ref_frames
    bits.u(1)  # gaps_in_frame_num_value_allowed_flag
    width_mbs = bits.exp_golomb() + 1
    height_units = bits.exp_golomb() + 1
    frame_mbs_only = bits.u(1)
    if not frame_mbs_only:
        bits.u(1)  # mb_adaptive_frame_field_flag
    bits.u(1)  # direct_8x8_inference_flag
    left = right = top = bottom = 0
    if bits.u(1):  # frame_cropping_flag
        left, right, top, bottom = (
            bits.exp_golomb(),
            bits.exp_golomb(),
            bits.exp_golomb(),
            bits.exp_golomb(),
        )
    # 4:2:0 crops in units of 2 pixels, twice that vertically for field coding
    unit_y = 2 * (2 - frame_mbs_only)
    width = 16 * width_mbs - 2 * (left + right)
    height = 16 * (2 - frame_mbs_only) * height_units - unit_y * (top + bottom)
    _check_dimensions(width, height, "the SPS")
    return width, height


def _skip_scaling_list(bits: _Bits, size: int) -> None:
    last = following = 8
    for _ in range(size):
        if following:
            following = (last + bits.signed_exp_golomb() + 256) % 256
        last = following or last


def _check_dimensions(width: int, height: int, where: str) -> None:
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise _fail(
            "even height and width",
            f"{where} gives {width} x {height}; both must be even and above 0",
        )


def _check_stts(data: bytes, stts: _Box) -> None:
    if stts.end - stts.start < 8:
        raise _fail("constant frame rate", "the stts box is too short")
    (count,) = struct.unpack_from(">I", data, stts.start + 4)
    if count != 1 or stts.end - stts.start < 16:
        raise _fail(
            "constant frame rate",
            f"stts holds {count} entries: frames do not all last the same time",
        )
    samples, delta = struct.unpack_from(">II", data, stts.start + 8)
    if samples < 1 or delta < 1:
        raise _fail(
            "constant frame rate", f"stts says {samples} frames of {delta} ticks"
        )
