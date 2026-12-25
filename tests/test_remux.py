"""Already-encoded input: VideoFile, remuxed losslessly or transcoded."""

from __future__ import annotations

import io
from fractions import Fraction
from typing import TYPE_CHECKING

import av
import datajoint as dj
import numpy as np
import pytest

from dj_mp4_codecs import Mp4Codec, VideoFile, check_mp4, encode_mp4

from .media import decode_all, full_box_table, movie, packets, pattern, psnr, stbl

if TYPE_CHECKING:
    from pathlib import Path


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


def test_retime_with_b_frames() -> None:
    source = movie(30, bframes=3, gop=10)
    stored = encode_mp4(VideoFile(source, fps=Fraction(50)))
    assert _rate(stored) == 50
    np.testing.assert_array_equal(decode_all(stored), decode_all(source))


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (movie(codec="libx265"), r"stores H\.264 video, got hevc; pass transcode=True"),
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


def test_odd_size_refused_even_when_transcoding() -> None:
    with pytest.raises(dj.DataJointError, match=r"even height and width, got 32 x 47"):
        encode_mp4(VideoFile(movie(codec="mpeg4", width=47), transcode=True))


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
        movie(codec="libx265"),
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


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (VideoFile(movie(), crf=20), r"apply only with transcode=True"),
        (VideoFile(movie(), gop=20), r"apply only with transcode=True"),
        (VideoFile(movie(), transcode=True, crf=0), r"crf"),
        (VideoFile(movie(), fps=0), r"fps"),
        (VideoFile(movie(), transcode=1), r"transcode as True or False"),  # type: ignore[arg-type]
        (VideoFile(b""), r"source is empty"),
        (VideoFile("/nonexistent/clip.mp4"), r"is not a file"),
        (VideoFile(123), r"as a path or bytes"),  # type: ignore[arg-type]
        (VideoFile(movie(), poster="first"), r"poster"),  # type: ignore[arg-type]
    ],
    ids=[
        "crf",
        "gop",
        "crf 0",
        "fps 0",
        "transcode int",
        "empty",
        "missing",
        "int",
        "poster",
    ],
)
def test_option_refusals(value: VideoFile, message: str) -> None:
    with pytest.raises(dj.DataJointError, match=message):
        Mp4Codec().validate(value)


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
    from dj_mp4_codecs import Mp4FormatError, _write  # noqa: PLC0415

    def reject(_: bytes) -> None:
        msg = "not a strict <mp4> file: H.264: the sample entry is 'avc3'"
        raise Mp4FormatError(msg)

    monkeypatch.setattr(_write, "check_mp4", reject)
    with pytest.raises(
        dj.DataJointError, match=r"cannot be stored.*'avc3'; pass transcode=True"
    ):
        encode_mp4(VideoFile(movie()))
