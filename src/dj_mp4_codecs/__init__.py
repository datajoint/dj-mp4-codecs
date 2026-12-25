"""
dj-mp4-codecs: video storage for DataJoint as browser-playable MP4 files
"""

from __future__ import annotations

from ._format import Mp4FormatError, Mp4IncompleteError, check_mp4
from ._quality import Quality, quality
from ._version import version as __version__
from .codecs import Mp4Codec, Mp4Ref, Video, VideoFile, encode_mp4, read_frames

__all__ = [
    "Mp4Codec",
    "Mp4FormatError",
    "Mp4IncompleteError",
    "Mp4Ref",
    "Quality",
    "Video",
    "VideoFile",
    "__version__",
    "check_mp4",
    "encode_mp4",
    "quality",
    "read_frames",
]
