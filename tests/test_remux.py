"""Already-encoded input: VideoFile, remuxed losslessly or transcoded."""

from __future__ import annotations

import io
import json
import sys
import tempfile
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import datajoint as dj
import numpy as np
import pytest

from dj_mp4_codecs import Mp4Codec, VideoFile, check_mp4, encode_mp4, read_frames

from .media import (
    b_frames,
    bt709_patch,
    decode_all,
    full_box_table,
    hevc_movie,
    hide_first_frames,
    joined,
    movie,
    needs_x265,
    packets,
    pattern,
    psnr,
    stbl,
    unchecked,
    with_cover_art,
    without_late_parameter_sets,
)


def _rate(mp4: bytes) -> Fraction:
    with av.open(io.BytesIO(mp4)) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate
        assert rate is not None
        return Fraction(rate.numerator, rate.denominator)


@pytest.mark.parametrize(
    "source",
    [
        movie(),
        movie(60, bframes=3, gop=25),
        movie(120, bframes=3, gop=30, open_gop=True),
        movie(fmt="mov"),
        movie(faststart=False),
        movie(rate=Fraction(30000, 1001), bframes=2),
    ],
    ids=["plain", "b-frames", "open gop", "mov", "moov at end", "ntsc"],
)
def test_remux_keeps_coded_frames(source: bytes) -> None:
    stored = encode_mp4(VideoFile(source))
    check_mp4(stored)
    # the coded frames are byte for byte the source's, in the same order
    assert packets(stored) == packets(source)
    # so they decode to exactly the same pictures
    np.testing.assert_array_equal(decode_all(stored), decode_all(source))


def test_remux_from_path(tmp_path: Path) -> None:
    source = movie(bframes=2)
    path = tmp_path / "clip.mp4"
    path.write_bytes(source)
    assert packets(encode_mp4(VideoFile(path))) == packets(source)
    assert packets(encode_mp4(VideoFile(str(path)))) == packets(source)


@pytest.mark.parametrize(
    "rate",
    [Fraction(30000, 1001), Fraction(24), Fraction(25, 2), Fraction(60000, 1001)],
)
def test_remux_takes_the_exact_rate(rate: Fraction) -> None:
    stored = encode_mp4(VideoFile(movie(8, rate=rate, bframes=2)))
    assert _rate(stored) == rate
    ((count, delta),) = full_box_table(stbl(stored)[b"stts"][0], 2)
    assert count == 8
    assert delta > 0


def test_remux_rate_from_a_fine_time_base() -> None:
    # 90 kHz ticks, 3003 per frame: exactly 30000/1001
    source = movie(6, rate=Fraction(30000, 1001), bframes=2, timescale=90000)
    with av.open(io.BytesIO(source)) as container:
        assert container.streams.video[0].time_base == Fraction(1, 90000)
    assert _rate(encode_mp4(VideoFile(source))) == Fraction(30000, 1001)


def test_variable_rate_refused_unless_retimed() -> None:
    source = movie(5, pts=[0, 1, 2, 4, 5])
    with pytest.raises(dj.DataJointError, match=r"no constant frame rate.*fps="):
        encode_mp4(VideoFile(source))
    stored = encode_mp4(VideoFile(source, fps=30))
    assert _rate(stored) == 30
    assert packets(stored) == packets(source)
    check_mp4(stored)


@pytest.mark.parametrize(
    "rate", [Fraction(30000, 1001), Fraction(30), Fraction(24000, 1001), Fraction(60)]
)
def test_rate_from_millisecond_timestamps(rate: Fraction) -> None:
    # timestamps rounded to milliseconds are 33 and 34 ms apart at 30 fps
    source = movie(90, rate=rate, timescale=1000)
    with av.open(io.BytesIO(source)) as container:
        assert container.streams.video[0].time_base == Fraction(1, 1000)
    stored = encode_mp4(VideoFile(source))
    assert _rate(stored) == rate
    assert packets(stored) == packets(source)
    assert _rate(encode_mp4(VideoFile(source, transcode=True))) == rate


def test_matroska_transcoded_at_its_rate() -> None:
    # Matroska timestamps are always in milliseconds
    source = movie(30, fmt="matroska", faststart=False)
    stored = encode_mp4(VideoFile(source, transcode=True))
    assert _rate(stored) == 30
    assert decode_all(stored).shape[0] == 30


def test_variable_rate_in_milliseconds_refused() -> None:
    pts = [0, 33, 67, 100, 150, 183, 217, 250]
    source = movie(8, pts=pts, time_base=Fraction(1, 1000))
    with pytest.raises(dj.DataJointError, match="no constant frame rate"):
        encode_mp4(VideoFile(source))
    with pytest.raises(dj.DataJointError, match="no constant frame rate"):
        encode_mp4(VideoFile(source, transcode=True))


@pytest.mark.parametrize(
    "source",
    [
        movie(60, bframes=3, gop=25),
        movie(120, bframes=3, gop=30, open_gop=True),
        movie(rate=Fraction(30000, 1001), bframes=2),
    ],
    ids=["b-frames", "open gop", "ntsc"],
)
def test_b_frame_sources_have_b_frames(source: bytes) -> None:
    """The sources asked for with B-frames have them, so the tests cover them."""
    assert b_frames(source) > 0


def test_retime_with_b_frames() -> None:
    source = movie(30, bframes=3, gop=10)
    assert b_frames(source) > 0
    stored = encode_mp4(VideoFile(source, fps=Fraction(50)))
    assert _rate(stored) == 50
    np.testing.assert_array_equal(decode_all(stored), decode_all(source))


@pytest.mark.parametrize(
    ("source", "message"),
    [
        pytest.param(
            hevc_movie(),
            r"stores H\.264 video, got hevc; pass transcode=True",
            marks=needs_x265,
        ),
        (movie(codec="mpeg4"), r"stores H\.264 video, got mpeg4; pass transcode=True"),
        (movie(pix_fmt="yuv422p"), r"\(yuv420p\), got yuv422p; pass transcode=True"),
        (movie(pix_fmt="yuv420p10le"), r"got yuv420p10le; pass transcode=True"),
        (movie(audio=True), r"also has audio streams.*drop_streams=True"),
        (movie(videos=2), r"one video stream, got 2"),
        (movie(audio_only=True), r"one video stream, got 0"),
        (b"not a video at all", r"cannot read the video file"),
    ],
    ids=[
        "hevc",
        "mpeg4",
        "4:2:2",
        "10-bit",
        "audio",
        "two videos",
        "no video",
        "garbage",
    ],
)
def test_refusals(source: bytes, message: str) -> None:
    with pytest.raises(dj.DataJointError, match=message):
        encode_mp4(VideoFile(source))


def test_size_change_partway_refused() -> None:
    def part(height: int, width: int, first: int) -> bytes:
        pts = list(range(first, first + 12))
        return movie(12, height, width, fmt="mpegts", faststart=False, pts=pts)

    same = joined(part(32, 48, 0), part(32, 48, 12))
    stored = encode_mp4(VideoFile(same))
    assert packets(stored) == packets(same)
    assert decode_all(stored).shape == (24, 32, 48, 3)
    source = joined(part(32, 48, 0), part(64, 96, 12))
    with pytest.raises(
        dj.DataJointError,
        match=r"changes size partway, from 32 x 48 to 64 x 96.*transcode=True",
    ):
        encode_mp4(VideoFile(source))
    with pytest.raises(dj.DataJointError, match="changes size between frames"):
        encode_mp4(VideoFile(source, transcode=True))


def test_new_decoder_configuration_partway_refused() -> None:
    from dj_mp4_codecs._write import _InBand  # noqa: PLC0415

    class Packet:
        """A packet whose side data replaces the decoder configuration."""

        is_keyframe = True

        def has_sidedata(self, kind: str) -> bool:
            return kind == "new_extradata"

        def get_sidedata(self, _: str) -> bytes:
            return b"\x00new configuration"

        def __bytes__(self) -> bytes:
            return b""

    _InBand(b"\x00new configuration", (48, 32), "").check(Packet())
    with pytest.raises(dj.DataJointError, match="decoder configuration partway"):
        _InBand(b"\x00old configuration", (48, 32), "").check(Packet())


def _joined_parts(second: str, *, open_gop: bool) -> bytes:
    """Two parts of 36 frames, the second with its own x264 parameters, joined."""

    def part(first: int, x264: str) -> bytes:
        return movie(
            36,
            fmt="mpegts",
            faststart=False,
            # from 8 on, so that B-frames give no negative dts to shift away
            pts=list(range(first + 8, first + 44)),
            bframes=2,
            open_gop=open_gop,
            x264=x264,
        )

    return joined(part(0, "qp=18"), part(36, second))


@pytest.mark.parametrize("second", ["qp=35", "qp=18:chroma-qp-offset=6"])
def test_parameter_change_that_keyframes_do_not_repeat_refused(second: str) -> None:
    """
    A read from such a keyframe would decode with the first part's parameters.

    MPEG-TS repeats the parameter sets at every keyframe, so they are removed
    from the second part's later ones, as MP4 files joined without re-encoding
    have them.
    """
    source = _joined_parts(second, open_gop=True)
    assert b_frames(source) > 0
    stripped = without_late_parameter_sets(source, keep=36)
    np.testing.assert_array_equal(decode_all(stripped), decode_all(source))
    with pytest.raises(
        dj.DataJointError,
        match=r"changes its encoding parameters partway.*transcode=True",
    ):
        encode_mp4(VideoFile(stripped))
    stored = encode_mp4(VideoFile(stripped, transcode=True))
    assert decode_all(stored).shape == (72, 32, 48, 3)


@pytest.mark.parametrize("open_gop", [False, True])
def test_parameter_change_that_keyframes_repeat_reads_back(open_gop: bool) -> None:
    source = _joined_parts("qp=35", open_gop=open_gop)
    stored = encode_mp4(VideoFile(source))
    full = decode_all(source)
    for index in range(len(full)):
        image = read_frames(stored, index, index + 1, fps=30, gray=False)
        np.testing.assert_array_equal(image[0], full[index], err_msg=str(index))


@pytest.mark.parametrize("rgb", [(255, 0, 0), (0, 255, 0), (200, 100, 50)])
def test_bt709_colors(rgb: tuple[int, int, int]) -> None:
    """HD video is BT.709; read as BT.601, its red (255, 0, 0) is (231, 0, 1)."""
    source = bt709_patch(rgb)
    remuxed = encode_mp4(VideoFile(source))
    transcoded = encode_mp4(VideoFile(source, transcode=True, crf=1))
    for stored in (remuxed, transcoded):
        image = read_frames(stored, 1, 2, fps=30, gray=False)[0]
        assert np.abs(image.astype(int) - rgb).max() <= 5


def test_numpy_encoder_options_serialize() -> None:
    from dj_mp4_codecs._write import _write  # noqa: PLC0415

    value = VideoFile(movie(), transcode=True, crf=np.int64(20), gop=np.int64(5))  # type: ignore[arg-type]
    with tempfile.TemporaryDirectory() as tmp:
        written = _write(value, Path(tmp) / "movie.mp4")
    assert json.loads(json.dumps([written.crf, written.gop])) == [20, 5]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows refuses the name")
def test_relative_path_with_a_colon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("2024-01-01T12:30:00.mp4").write_bytes(movie())
    assert packets(encode_mp4(VideoFile("2024-01-01T12:30:00.mp4"))) == packets(movie())


def test_odd_size_refused_even_when_transcoding() -> None:
    with pytest.raises(dj.DataJointError, match=r"even height and width, got 32 x 47"):
        encode_mp4(VideoFile(movie(codec="mpeg4", width=47), transcode=True))


def test_cover_art_is_not_a_video_stream() -> None:
    source = with_cover_art(movie())
    with av.open(io.BytesIO(source)) as container:
        assert len(container.streams.video) == 2
    with pytest.raises(
        dj.DataJointError, match=r"also has attached picture streams.*drop_streams"
    ):
        encode_mp4(VideoFile(source))
    for value in (
        VideoFile(source, drop_streams=True),
        VideoFile(source, drop_streams=True, transcode=True),
    ):
        stored = encode_mp4(value)
        check_mp4(stored)
        assert decode_all(stored).shape == (24, 32, 48, 3)
    assert packets(encode_mp4(VideoFile(source, drop_streams=True))) == packets(movie())


def test_edit_list_hiding_frames_refused() -> None:
    source = hide_first_frames(movie(24), 2)
    with pytest.raises(dj.DataJointError, match="edit list hides some of its frames"):
        encode_mp4(VideoFile(source))
    stored = encode_mp4(VideoFile(source, transcode=True))
    assert decode_all(stored).shape[0] == 22


def test_drop_streams() -> None:
    source = movie(audio=True)
    stored = encode_mp4(VideoFile(source, drop_streams=True))
    check_mp4(stored)
    assert packets(stored) == packets(source)
    with av.open(io.BytesIO(stored)) as container:
        assert len(container.streams) == 1


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(hevc_movie(), marks=needs_x265),
        movie(codec="mpeg4"),
        movie(pix_fmt="yuv444p"),
        movie(pix_fmt="yuv420p10le"),
        movie(bframes=3),
    ],
    ids=["hevc", "mpeg4", "4:4:4", "10-bit", "h264"],
)
def test_transcode(source: bytes) -> None:
    stored = encode_mp4(VideoFile(source, transcode=True, crf=10, gop=5))
    check_mp4(stored)
    original, result = decode_all(source), decode_all(stored)
    assert result.shape == original.shape
    assert psnr(result, original) > 30
    # encoded the codec's way: a keyframe every 5 frames, no B-frames
    table = stbl(stored)
    assert [n for (n,) in full_box_table(table[b"stss"][0], 1)] == list(range(1, 25, 5))
    assert b"ctts" not in table


SOURCE = movie()


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"crf": 20}, r"apply only with transcode=True"),
        ({"gop": 20}, r"apply only with transcode=True"),
        ({"transcode": True, "crf": 0}, r"crf"),
        ({"transcode": True, "gop": 601}, r"gop"),
        ({"fps": 0}, r"fps"),
        ({"fps": Decimal("NaN")}, r"fps"),
        ({"transcode": 1}, r"transcode as True or False"),
        ({"drop_streams": "yes"}, r"drop_streams as True or False"),
        ({"source": b""}, r"source is empty"),
        ({"source": "/nonexistent/clip.mp4"}, r"is not a file"),
        ({"source": 123}, r"as a path or bytes"),
        ({"poster": "first"}, r"poster"),
    ],
    ids=[
        "crf",
        "gop",
        "crf 0",
        "gop too long",
        "fps 0",
        "fps decimal nan",
        "transcode int",
        "drop_streams str",
        "empty",
        "missing",
        "int",
        "poster",
    ],
)
def test_option_refusals(fields: dict[str, Any], message: str) -> None:
    """Refused when the VideoFile is made, and by the codec, with the same message."""
    defaults: dict[str, Any] = {"source": SOURCE}
    fields = defaults | fields
    with pytest.raises(dj.DataJointError, match=message) as made:
        VideoFile(**fields)
    value = unchecked(VideoFile, **fields)
    with pytest.raises(dj.DataJointError, match=message) as validated:
        Mp4Codec().validate(value)
    assert str(validated.value) == str(made.value)


def test_contents_are_read_on_insert() -> None:
    """Made without reading the file: what is in it is checked on insert."""
    value = VideoFile(movie(codec="mpeg4"))
    Mp4Codec().validate(value)
    with pytest.raises(dj.DataJointError, match=r"stores H\.264 video, got mpeg4"):
        encode_mp4(value)


def test_one_frame_file() -> None:
    source = movie(1)
    stored = encode_mp4(VideoFile(source))
    assert packets(stored) == packets(source)
    assert _rate(stored) == 30


def test_transcoded_input_is_close_to_pattern() -> None:
    frames = pattern(24, 32, 48)
    stored = encode_mp4(VideoFile(movie(codec="mpeg4"), transcode=True))
    assert psnr(decode_all(stored), frames) > 25


def test_files_failing_the_format_check_are_not_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dj_mp4_codecs import Mp4FormatError, _format  # noqa: PLC0415

    def reject(_: bytes) -> None:
        msg = "not a strict <mp4> file: H.264: the sample entry is 'avc3'"
        raise Mp4FormatError(msg)

    monkeypatch.setattr(_format, "check_mp4", reject)
    with pytest.raises(
        dj.DataJointError, match=r"cannot be stored.*'avc3'; pass transcode=True"
    ):
        encode_mp4(VideoFile(movie()))
