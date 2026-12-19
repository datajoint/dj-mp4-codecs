from __future__ import annotations

import importlib.metadata

import datajoint as dj

import dj_mp4_codecs as m


def test_version():
    assert importlib.metadata.version("dj_mp4_codecs") == m.__version__


def test_entry_point():
    (entry_point,) = importlib.metadata.entry_points(
        group="datajoint.codecs", name="mp4"
    )
    assert entry_point.load() is m.Mp4Codec


def test_codec_registered():
    assert isinstance(dj.get_codec("mp4"), m.Mp4Codec)
