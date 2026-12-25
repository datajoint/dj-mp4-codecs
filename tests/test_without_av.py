"""Without PyAV: the package imports, reads metadata, and says how to install av."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
import textwrap
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from dj_mp4_codecs import Mp4Codec, Mp4Ref, Video, VideoFile, check_mp4, encode_mp4

from .media import MemoryBackend, pattern

if TYPE_CHECKING:
    import io

META = {
    "path": "m.mp4", "store": None, "dtype": "uint8", "shape": [4, 16, 16, 3],
    "fps": 29.97002997, "rate": "30000/1001", "codec": "h264", "profile": "high",
    "pix_fmt": "yuv420p", "gop": 30, "crf": 18, "provenance": "encode",
    "lossless": False, "poster": "m.png", "poster_frame": 0,
}  # fmt: skip


MP4 = encode_mp4(Video(pattern(4, 16, 16), fps=Fraction(30000, 1001)))


@pytest.fixture
def no_av(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `import av` fail, as it does when av is not installed."""
    monkeypatch.setitem(sys.modules, "av", None)


@pytest.mark.usefixtures("no_av")
def test_metadata_without_av() -> None:
    ref = Mp4Ref(META, MemoryBackend())
    assert ref.shape == (4, 16, 16, 3)
    assert ref.dtype == np.dtype(np.uint8)
    assert str(ref.fps) == str(ref.rate) == "30000/1001"
    assert ref.metadata == META
    assert ref.size_recorded == ("size" in META)
    assert (ref.provenance, ref.poster_path) == ("encode", "m.png")
    assert Mp4Codec().referenced_paths(META) == [("m.mp4", None), ("m.png", None)]


@pytest.mark.usefixtures("no_av")
@pytest.mark.parametrize(
    "action",
    [
        lambda: encode_mp4(Video(pattern(2, 16, 16), fps=30)),
        lambda: encode_mp4(VideoFile(b"\x00" * 16)),
        lambda: Mp4Ref(META, MemoryBackend({"m.mp4": b""})).frame(0),
        lambda: Mp4Ref(META, MemoryBackend({"m.mp4": b""})).load(),
    ],
    ids=["encode", "remux", "frame", "load"],
)
def test_av_needed_says_how_to_install(action: Any) -> None:
    with pytest.raises(ImportError, match=r"pip install 'dj-mp4-codecs\[av\]'"):
        action()


class _NoReads(MemoryBackend):
    """A backend that fails any read."""

    def get_buffer(self, path: str) -> bytes:
        msg = f"downloaded {path} though decoding cannot start"
        raise AssertionError(msg)

    def open(self, path: str, _mode: str) -> io.BytesIO:
        msg = f"opened {path} though decoding cannot start"
        raise AssertionError(msg)


@pytest.mark.usefixtures("no_av")
@pytest.mark.parametrize(
    "action",
    [
        lambda ref: ref.frame(0),
        lambda ref: ref[1:3],
        lambda ref: ref.load(),
    ],
    ids=["frame", "slice", "load"],
)
def test_reads_without_av_download_nothing(action: Any) -> None:
    with pytest.raises(ImportError, match="dj-mp4-codecs"):
        action(Mp4Ref(META, _NoReads()))


@pytest.mark.usefixtures("no_av")
def test_stored_file_without_av() -> None:
    """The stored file's size, bytes, and format check need no PyAV."""
    data = MP4
    backend = MemoryBackend({"m.mp4": data})
    ref = Mp4Ref({**META, "size": len(data)}, backend)
    assert ref.file_size == len(data)
    assert ref.read_head(64) == data[:64]
    with ref.open() as file:
        assert file.read() == data
    ref.check()
    assert Mp4Ref(META, backend).file_size == len(data)  # from the store


@pytest.mark.usefixtures("no_av")
def test_validation_without_av() -> None:
    Mp4Codec().validate(Video(pattern(2, 16, 16), fps=30))
    Mp4Codec().validate(VideoFile(b"\x00" * 16))
    with pytest.raises(ValueError, match="not a strict"):
        check_mp4(b"\x00" * 16)


def test_import_without_av() -> None:
    """A fresh interpreter where av cannot be imported."""
    script = textwrap.dedent(
        """
        import sys
        sys.modules["av"] = None
        import datajoint as dj
        import dj_mp4_codecs
        from dj_mp4_codecs import Mp4Codec, Video, encode_mp4
        assert isinstance(dj.get_codec("mp4"), Mp4Codec)
        assert "av" not in sys.modules or sys.modules["av"] is None
        try:
            encode_mp4(Video(__import__("numpy").zeros((1, 2, 2), "uint8"), fps=1))
        except ImportError as error:
            assert "dj-mp4-codecs[av]" in str(error)
        else:
            raise AssertionError("encoding without av did not raise")
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_av_is_an_optional_extra() -> None:
    requires = importlib.metadata.requires("dj_mp4_codecs") or []
    av = [r.replace(" ", "").replace("'", '"') for r in requires if r.startswith("av")]
    assert av
    assert all('extra=="av"' in r for r in av)
