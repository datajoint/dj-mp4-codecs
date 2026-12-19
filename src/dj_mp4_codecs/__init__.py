"""
dj-mp4-codecs: video storage for DataJoint as browser-playable MP4 files
"""

from __future__ import annotations

from ._version import version as __version__
from .codecs import Mp4Codec, Mp4Ref, Video, encode_mp4, read_frames

__all__ = ["Mp4Codec", "Mp4Ref", "Video", "__version__", "encode_mp4", "read_frames"]
