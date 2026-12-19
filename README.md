# dj-mp4-codecs

DataJoint codecs for storing videos as H.264 MP4 files with schema-addressed
paths.

## Overview

This package provides a DataJoint codec that stores stacks of `uint8` frames,
grayscale or RGB, as MP4 files in object storage, using DataJoint's
schema-addressed storage system. Every stored file is an H.264 video that web
browsers play natively, so a stored recording can be watched from its URL
without converting it. Reading back is lazy: the shape and frame rate are known
without I/O, and a range of frames is decoded from the nearest keyframe instead
of from the start of the file.

H.264 compression with 4:2:0 chroma subsampling is **lossy**: decoded frames are
close to the inserted ones, not equal to them. Store arrays that must come back
exactly with `<npy@>`, or single images with
[`<png@>`](https://github.com/datajoint/dj-png-codecs).

## Features

- **Playable files**: every stored video is an H.264 MP4 that browsers play
  natively, and that starts playing before it has fully downloaded
- **Lazy loading**: shape, dtype, and frame rate are known without downloading
  the file
- **Random access**: `ref[i]` and `ref[a:b]` decode fewer than one keyframe
  interval of frames they do not return; on remote stores only the byte ranges
  needed are read
- **Strict input**: values the codec cannot write as given are refused with a
  message saying why, never silently converted
- **Schema-addressed storage**: paths mirror the database structure
  (`{schema}/{table}/{pk}/{field}_{token}.mp4`)
- **Automatic registration**: the codec is available after installation

## Installation

```bash
pip install dj-mp4-codecs
```

Requires Python 3.10 or later, `datajoint>=2.3.4`, and
[PyAV](https://pyav.basswood-io.com/) (`av`), which is installed with the
package and brings its own FFmpeg build with the x264 encoder.

## Quick Start

```python
import datajoint as dj
import numpy as np
from dj_mp4_codecs import Video

schema = dj.Schema("my_schema")


@schema
class Recording(dj.Manual):
    definition = """
    recording_id : int32
    ---
    movie : <mp4@>          # H.264 MP4, playable in a browser
    """


frames = np.zeros((300, 480, 640), np.uint8)  # (frames, height, width)
Recording.insert1({"recording_id": 1, "movie": Video(frames, fps=30)})

# Fetch returns a lazy reference
ref = (Recording & {"recording_id": 1}).fetch1("movie")
print(ref.shape, ref.fps)  # (300, 480, 640) 30, without downloading
clip = ref[100:130]  # decodes from the keyframe at or before frame 100
movie = np.asarray(ref)  # decodes every frame
```

## Configuration

Configure your object storage in DataJoint:

```python
dj.config["stores"] = {
    "mystore": {
        "protocol": "s3",
        "endpoint": "s3.amazonaws.com",
        "bucket": "my-bucket",
        "location": "datajoint",
    }
}
```

## Codecs

### `<mp4@>` / `<mp4@store>`

Store videos as MP4 files with schema-addressed paths.

**Values.** An array does not say how fast to play it, so the codec takes a
`Video`, which carries the frames together with the frame rate:

```python
Video(frames, fps, crf=18, gop=30)
```

| field    | meaning                                                                                |
| -------- | -------------------------------------------------------------------------------------- |
| `frames` | `uint8` array, (frames, height, width) for grayscale or (frames, height, width, 3) RGB |
| `fps`    | frames per second: an `int`, `float`, or `fractions.Fraction`, 1/1001 to 1000          |
| `crf`    | x264 constant rate factor, 1 to 51; lower is better quality and larger files           |
| `gop`    | frames from one keyframe to the next, 1 to 600                                         |

A float `fps` is read as the nearest fraction with a denominator of at most
1001, so `29.97` is stored as 2997/100; give NTSC rates as
`Fraction(30000, 1001)`.

**Refused values.** The codec raises `DataJointError`, and stores nothing, for:

- a bare array, or anything else that is not a `Video`
- frames that are not `uint8`, not of shape (frames, height, width) or (frames,
  height, width, 3), or that hold no frames
- an odd height or width (see below)
- a missing, non-numeric, non-finite, zero, negative, too low (below 1/1001), or
  too high `fps`, or one that no fraction with a denominator of at most 1001
  matches to within one part in a million
- `crf` or `gop` out of range

**Even height and width.** H.264 with 4:2:0 chroma stores one color sample for
each 2 × 2 block of pixels, so both dimensions must be even. The codec refuses
odd dimensions instead of padding them: padding would make the stored video a
different shape from the inserted array, and cropping it back on decode would
rely on metadata that players ignore, so the file in the store would no longer
show what was inserted. Crop (`frames[:, : h // 2 * 2, : w // 2 * 2]`) or pad
the frames yourself, knowing which you chose.

**Fetching.** Fetch returns an `Mp4Ref`:

| expression                      | result                                                      |
| ------------------------------- | ----------------------------------------------------------- |
| `ref.shape`, `ref.dtype`        | as inserted, without I/O                                    |
| `ref.fps`, `ref.gop`            | the frame rate as a `Fraction`, and the keyframe interval   |
| `ref[i]`, `ref.frame(i)`        | one frame                                                   |
| `ref[a:b]`, `ref.frames(a, b)`  | frames `a` to `b - 1`, decoded from the keyframe before `a` |
| `ref.load()`, `np.asarray(ref)` | every frame, cached on the reference                        |

Grayscale videos are returned as (frames, height, width) from the luma plane,
RGB videos as (frames, height, width, 3). Values are `uint8`.

**Stored metadata.** The database column holds JSON:

```json
{
  "path": "my_schema/recording/recording_id=1/movie_x8f2a1.mp4",
  "store": "mystore",
  "dtype": "uint8",
  "shape": [300, 480, 640],
  "fps": 30.0,
  "rate": "30",
  "codec": "h264",
  "profile": "high",
  "pix_fmt": "yuv420p",
  "gop": 30,
  "crf": 18
}
```

`rate` is the exact frame rate as a fraction; `fps` is the same rate as a
number, for queries.

## Output format

Every file the codec writes satisfies these invariants. Each can be checked from
the file's bytes with an ISO base media file format (MP4) box reader; the tests
in `tests/test_format.py` do exactly that.

1. **File type first.** The file starts with an `ftyp` box (bytes 4 to 8 are
   `ftyp`) with major brand `isom` and compatible brands including `avc1`.
2. **Fast start.** There is exactly one `moov` box and one `mdat` box at the top
   level, and `moov` comes before `mdat`, so a player can start before the media
   data has arrived. The codec writes `ftyp`, `moov`, `free`, `mdat`. The track
   may carry an `edts`/`elst` edit list; its one entry starts at media time 0.
3. **One video track, no audio.** `moov` holds exactly one `trak`; its `hdlr`
   handler type is `vide`. There is no `soun` track, nor any other track.
4. **H.264 High profile.** The track's `stsd` holds exactly one sample entry,
   `avc1`, whose width and height are the frames' width and height. Its `avcC`
   box has configuration version 1 and profile indication 100 (High).
5. **4:2:0, 8 bits.** The pixel format is `yuv420p`, BT.601 limited range,
   tagged as such in the H.264 stream (colour primaries, transfer, and matrix
   `smpte170m`). Grayscale frames are written as the luma plane with neutral
   chroma.
6. **Constant frame rate.** The `stts` box has exactly one entry: every frame
   lasts the same time, `1 / fps`.
7. **Regular keyframes, no B-frames.** The `stss` box lists samples 1, 1 +
   `gop`, 1 + 2 × `gop`, …: a keyframe exactly every `gop` frames, and no
   others. There is no `ctts` box: frames are stored in display order.

Invariants 2 to 6 are what browsers need to play the file natively; invariant 7
bounds a random read to decoding at most `gop` frames.

## Development

### Setup

```bash
git clone https://github.com/datajoint/dj-mp4-codecs.git
cd dj-mp4-codecs
uv sync
```

### Testing

```bash
uv run pytest
```

The format tests run without Docker. The database tests start MySQL and a MinIO
S3 server in Docker through testcontainers, run against both a local folder and
an S3 bucket, and are skipped when Docker is not available. Set `MINIO_IMAGE` to
use a different MinIO image.

### Code Style

This project uses [Ruff](https://docs.astral.sh/ruff/) for linting and
formatting:

```bash
ruff check src tests
ruff format src tests
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

Apache License 2.0. Copyright 2026 DataJoint Inc. See [LICENSE](LICENSE) for
details.

PyAV's binary wheels bundle FFmpeg with the x264 encoder, which is licensed
under the GPL. Check that this suits you before redistributing them.

## Related Projects

- [DataJoint](https://datajoint.com) - Framework for scientific data pipelines
- [dj-png-codecs](https://github.com/datajoint/dj-png-codecs) - DataJoint codecs
  for images as PNG files
- [dj-zarr-codecs](https://github.com/datajoint/dj-zarr-codecs) - DataJoint
  codecs for Zarr arrays
- [datajoint-python](https://github.com/datajoint/datajoint-python) - DataJoint
  for Python

## Documentation & Support

- [DataJoint Documentation](https://docs.datajoint.com) - Complete DataJoint
  documentation
- [GitHub Issues](https://github.com/datajoint/dj-mp4-codecs/issues) - Report
  bugs and request features
