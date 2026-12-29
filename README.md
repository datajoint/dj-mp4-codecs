# dj-mp4-codecs

DataJoint codecs for storing videos as H.264 MP4 files with schema-addressed
paths.

## Overview

This package provides a DataJoint codec that stores videos as MP4 files in
object storage, using DataJoint's schema-addressed storage system. It takes
stacks of `uint8` frames, grayscale or RGB, and encodes them; or it takes H.264
files that are already encoded and stores their coded frames as they are. Every
stored file is an H.264 video in one strict format that web browsers play
natively, so a stored recording can be watched from its URL without converting
it. Reading back is lazy: the shape and frame rate are known without I/O, and a
range of frames is decoded from the nearest keyframe instead of from the start
of the file.

H.264 compression with 4:2:0 chroma subsampling is **lossy**: frames encoded
from an array decode close to the inserted ones, not equal to them. Store arrays
that must come back exactly with `<npy@>`, or single images with
[`<png@>`](https://github.com/datajoint/dj-png-codecs). A file that is already
H.264 is stored without re-encoding it, so it loses nothing more.

## Features

- **Playable files**: every stored video is an H.264 MP4 that browsers play
  natively, and that starts playing before it has fully downloaded
- **One format, checkable**: every stored file satisfies the invariants under
  [Output format](#output-format), and `check_mp4` checks them from the file's
  first bytes
- **Lossless remux**: an H.264 MP4 or MOV file is stored with its coded frames
  copied byte for byte, so it decodes to exactly the frames the source decodes
  to
- **Lazy loading**: shape, dtype, and frame rate are known without downloading
  the file, or installing PyAV
- **Random access**: `ref[i]` and `ref[a:b]` decode from the nearest keyframe
  that gives the frames asked for, not from the start of the file; on remote
  stores only the byte ranges needed are read
- **Poster images**: optionally, one frame is stored as a PNG file next to the
  movie, and garbage collection removes it with the movie
- **The stored file, without PyAV**: `ref.file_size`, `ref.read_head()`,
  `ref.open()`, and `ref.check()` give the stored MP4 file's size, bytes, and
  format check
- **Measured quality**: `quality()` and `ref.compare()` give each frame's PSNR
  and peak error against the inserted frames
- **Strict input**: values the codec cannot write as given are refused with a
  message saying why, never silently converted, when the `Video` or `VideoFile`
  is made
- **Schema-addressed storage**: paths mirror the database structure
  (`_schema/{schema}/{table}/{pk}/{field}_{token}.mp4`)
- **Automatic registration**: the codec is available after installation

## Installation

```bash
pip install 'dj-mp4-codecs[av]'
```

Requires Python 3.10 or later and `datajoint>=2.3.4`. The `av` extra installs
[PyAV](https://pyav.basswood-io.com/), which brings its own FFmpeg build with
the x264 encoder. Encoding, remuxing, and decoding frames need it.

Without the extra (`pip install dj-mp4-codecs`), the package still imports and
registers `<mp4@>`: tables declare, rows fetch, and an `Mp4Ref` gives the shape,
dtype, frame rate, and other stored metadata, and `check_mp4` works. Inserting
or decoding frames then raises `ImportError`, saying to install the extra.

A store in S3 also needs DataJoint's `s3` extra:
`pip install 'dj-mp4-codecs[av]' 'datajoint[s3]'`.

## Quick Start

```python
import datajoint as dj
import numpy as np
from dj_mp4_codecs import Video, VideoFile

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

# an H.264 file from a camera, stored without re-encoding
Recording.insert1({"recording_id": 2, "movie": VideoFile("session.mp4")})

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
    "default": "mystore",
    "mystore": {
        "protocol": "s3",
        "endpoint": "s3.amazonaws.com",
        "bucket": "my-bucket",
        "location": "datajoint",
    },
}
```

`<mp4@>` uses the default store, and `<mp4@mystore>` a named one. Files go under
the store's `schema_prefix`, which is `_schema` unless the store sets another.

## Codecs

### `<mp4@>` / `<mp4@store>`

Store videos as MP4 files with schema-addressed paths. The codec takes two kinds
of values: a `Video`, frames to encode, and a `VideoFile`, a file already
encoded.

#### Frames: `Video`

An array does not say how fast to play it, so the codec takes a `Video`, which
carries the frames together with the frame rate:

```python
Video(frames, fps, crf=18, gop=30, poster=None, frame_axis=0)
```

`poster` and `frame_axis` are keyword-only.

| field        | meaning                                                                                |
| ------------ | -------------------------------------------------------------------------------------- |
| `frames`     | `uint8` array, (frames, height, width) for grayscale or (frames, height, width, 3) RGB |
| `fps`        | frames per second, 1/1001 to 1000: an `int`, `float`, `Decimal`, or `Fraction`         |
| `crf`        | x264 constant rate factor, 1 to 51; lower is better quality and larger files           |
| `gop`        | frames from one keyframe to the next, 1 to 600                                         |
| `poster`     | `True` to store the first frame as a PNG poster, or the index of the frame to store    |
| `frame_axis` | the axis that counts frames: `0`, or `-1` for frames last (see below)                  |

A float `fps` is read as the nearest fraction with a denominator of at most
1001, so `29.97` is stored as 2997/100; give NTSC rates as
`Fraction(30000, 1001)`. A `decimal.Decimal` is read exactly, as a `Fraction`
is, and then the same rule applies: `Decimal("29.970")` and `Decimal("29.97")`
are 2997/100, and `Decimal("23.976")` is 2997/125, exactly the rate written, not
the NTSC rate 24000/1001 a millionth away. These are accepted, not refused with
a hint to use the NTSC fraction: a decimal rate is exactly a fraction the codec
can store, and the float `29.97` was already stored as 2997/100. A `Decimal`
that is not finite (`NaN`, `sNaN`, `Infinity`) is refused.

**Grayscale with a channel axis.** A channel axis of length 1, as in (frames,
height, width, 1), or (height, width, 1, frames) with `frame_axis=-1`, is
grayscale: it is dropped, and the video is stored, described in the metadata,
and fetched as (frames, height, width). Only 1 and 3 channels are accepted.

**Frames on the last axis.** Some recordings come as (height, width, frames), or
(height, width, 3, frames) for RGB. Pass `frame_axis=-1` for these layouts, and
(height, width, 1, frames); no others are accepted. The default stays frames
first, and the codec does not guess: a (480, 640, 300) array is 480 frames of
640 × 300 pixels unless `frame_axis=-1` says otherwise. When an array is refused
with the default and would be accepted with `frame_axis=-1`, the error message
says so. Fetched videos are always frames first.

**Checked when made.** `Video(...)` checks its arguments when it is made, and
raises the `DataJointError` that inserting it would: dtype, shape, frame axis,
`fps`, `crf`, `gop`, and the poster index against the number of frames. These
checks are cheap: they read the array's shape and dtype, not its values.
`Mp4Codec.validate` runs them again on insert, since an array can be changed in
place after the `Video` is made.

#### Encoded files: `VideoFile`

```python
VideoFile(
    source,
    fps=None,
    transcode=False,
    drop_streams=False,
    crf=None,
    gop=None,
    poster=None,
)
```

`source` is a path (`str` or `os.PathLike`) or the file's bytes; the other
fields are keyword-only. `VideoFile(...)` checks its arguments when it is made,
as `Video` does: their types and ranges, that `crf` and `gop` come with
`transcode=True`, and that a path is a file. It does not open the file: reading
its streams and frames needs PyAV and, for a large file, time, so that is left
to the insert, which refuses a source that cannot be stored before writing
anything. By default the file is **remuxed**: its coded H.264 frames are copied
into the codec's file format with PyAV, without decoding or re-encoding them,
and the result is moved to fast start. The stored file decodes to exactly the
frames the source decodes to; the tests check this, and that each frame's coded
bytes are unchanged.

A source can be remuxed when it is an MP4 or MOV file whose one video stream is
H.264, 4:2:0 at 8 bits per sample (`yuv420p`, or `yuvj420p`, the same layout
tagged full range), with an even height and width, that starts with a keyframe.
Its profile, color tags, keyframe positions, and B-frames are kept as they are.
The picture format must not change partway: every sequence parameter set in the
stream's packets must give the size, chroma format, and bit depth of the one in
the file's `avcC` box, as a file joined from parts encoded at different sizes
would not. If the encoding parameters (the sequence or picture parameter sets)
change partway, as in a file joined from parts encoded with different settings,
every later keyframe must repeat the new ones; otherwise a read from that
keyframe would decode wrong pictures, and the file is refused. An attached
picture (cover art) does not count as a video stream.

| field          | meaning                                                                                                           |
| -------------- | ----------------------------------------------------------------------------------------------------------------- |
| `fps`          | by default the frame rate is read exactly from the source's timestamps; give it to retime the frames at this rate |
| `transcode`    | `True` to decode the source and re-encode it as a `Video` is encoded, instead of copying its frames               |
| `drop_streams` | `True` to store the video alone when the source also has audio, data, or subtitle streams                         |
| `crf`, `gop`   | encoder settings, only with `transcode=True`; the defaults are those of `Video`                                   |
| `poster`       | as for `Video`                                                                                                    |

**Frame rate.** Without `fps`, the source's frame timestamps must be evenly
spaced, and the rate is exactly one frame per spacing: 1001 ticks of a 30000 Hz
clock is stored as 30000/1001, never as 29.97. A source whose timestamps are not
evenly spaced (a variable frame rate) is refused, since one rate would not
describe it. One exception: a container with a coarse time base rounds each
timestamp to a tick, so 30000/1001 fps in milliseconds (as in every Matroska
file) gives intervals of 33 and 34 ms. When every timestamp is less than one
tick from where an integer rate, or an NTSC rate `n × 1000/1001`, would place
it, and a frame lasts at least 8 ticks, that rate is taken (the one nearest the
mean rate, if several fit). With `fps=`, the frames are kept in display order
and given that constant rate; their coded bytes are unchanged, and the metadata
records `retimed: true` unless the source's timestamps already give that rate.
The timestamps of the stored file are rewritten in either case: frame `i` is
shown at `i / fps`.

**Other streams.** The stored file holds one video track and nothing else. A
source with audio, data (such as timecode), or subtitle streams, or an attached
picture, is refused, unless `drop_streams=True`, which leaves them out.

**Transcoding.** A source that cannot be remuxed (another codec, such as HEVC; a
pixel format other than 4:2:0 at 8 bits; a container other than MP4 or MOV; an
edit list that hides frames; a picture size or format that changes partway) is
refused with a message suggesting `transcode=True`. With it, the source is
decoded, converted to RGB, and encoded with the codec's own settings (`crf`,
`gop`, High profile, no B-frames), as a `Video` would be. Decoded frames are
then close to the source's, not equal to them. `transcode=True` always
re-encodes, also a source that could be remuxed. It does not change the size: an
odd height or width is refused even then. Frames are stored as they are coded: a
rotation or a pixel aspect ratio that the source only asks players to apply, as
phones record for upright videos, is not carried over. A remux keeps both.

The stored metadata records which of these happened (`provenance`: `"encode"`,
`"remux"`, or `"transcode"`), whether the stored coded frames are the inserted
ones (`lossless`: true only for a remux), and whether `fps=` replaced the
source's timing (`retimed`).

#### Refused values

`Video` and `VideoFile` raise `DataJointError` when they are made, and the codec
raises it on insert, storing nothing, for:

- a bare array, or anything else that is not a `Video` or `VideoFile`
- frames that are not `uint8`, not of shape (frames, height, width), (frames,
  height, width, 1), or (frames, height, width, 3) (or with `frame_axis=-1`,
  (height, width, frames), (height, width, 1, frames), or (height, width, 3,
  frames)), or that hold no frames; a `frame_axis` other than 0 or -1
- an odd height or width (see below), in a `Video` or a `VideoFile`
- a missing, non-numeric, non-finite, zero, negative, too low (below 1/1001), or
  too high `fps`, or one that no fraction with a denominator of at most 1001
  matches to within one part in a million
- `crf` or `gop` out of range, or given to a `VideoFile` without
  `transcode=True`
- a `poster` that is not `True`, `False`, `None`, or the index of a frame; for a
  `VideoFile`, an index out of range is refused once the source's frames are
  counted, before any remuxing or transcoding
- a `VideoFile` whose source is not a file or bytes, does not open as a video,
  or has no video stream or more than one
- on insert, unless `transcode=True`: a `VideoFile` that is not H.264, not 4:2:0
  at 8 bits, not MP4 or MOV, does not start with a keyframe, has frames that its
  edit list hides, or changes its picture size, chroma format, or bit depth
  partway
- a `VideoFile` with other streams, unless `drop_streams=True`
- a `VideoFile` with frames without timestamps or with repeated timestamps, or,
  without `fps`, with timestamps that are not evenly spaced

**Even height and width.** H.264 with 4:2:0 chroma stores one color sample for
each 2 × 2 block of pixels, so both dimensions must be even. The codec refuses
odd dimensions instead of padding them: padding would make the stored video a
different shape from the inserted array, and cropping it back on decode would
rely on metadata that players ignore, so the file in the store would no longer
show what was inserted. Crop (`frames[:, : h // 2 * 2, : w // 2 * 2]`) or pad
the frames yourself, knowing which you chose.

#### Poster

With `poster=True` (the first frame) or `poster=i` (frame `i`; negative counts
from the end), the codec also stores that frame as a PNG image at the movie's
path with `.png` for `.mp4`:

```
_schema/my_schema/recording/recording_id=1/movie_x8f2a1.mp4
_schema/my_schema/recording/recording_id=1/movie_x8f2a1.png
```

The image is the frame as the stored movie decodes it, gray (8-bit grayscale)
for gray videos and RGB otherwise; a remuxed video is RGB. It is written as
strictly as `<png@>` writes images: the signature, `IHDR`, one `IDAT`, and
`IEND`, and no other chunk; 8 bits per sample, not interlaced. The metadata
names it (`poster`, `poster_frame`), and the codec's `referenced_paths()`
returns it with the movie, so DataJoint's garbage collection counts it as
referenced while the row exists and removes it with the movie after the row is
deleted.

#### Fetching

Fetch returns an `Mp4Ref`:

| expression                             | result                                                         |
| -------------------------------------- | -------------------------------------------------------------- |
| `ref.shape`, `ref.dtype`               | as stored, without I/O                                         |
| `ref.fps`, `ref.rate`                  | the frame rate, exactly, as a `Fraction`: one value, two names |
| `ref.gop`                              | the keyframe interval                                          |
| `ref.crf`                              | the x264 constant rate factor, or `None` for a remuxed video   |
| `ref.provenance`                       | `"encode"`, `"remux"`, or `"transcode"`                        |
| `ref.lossless`                         | whether the stored coded frames are the inserted ones          |
| `ref.retimed`                          | whether `fps=` replaced the source's timing                    |
| `ref.poster_path`                      | the poster's store path, or `None`                             |
| `ref.poster()`                         | the poster image, downloaded and decoded                       |
| `ref.metadata`                         | a copy of the stored metadata (below), as a `dict`             |
| `ref.file_size`                        | the stored MP4 file's length in bytes                          |
| `ref.size_recorded`                    | whether the metadata records `size`                            |
| `ref.read_head(n=65536)`               | the file's first `n` bytes, read as a byte range               |
| `ref.open()`                           | the stored file, as a seekable binary file object              |
| `ref.check()`                          | `check_mp4` on the file's leading bytes                        |
| `ref.compare(original)`                | each frame's PSNR and peak error against `original`            |
| `ref.compare(..., return_frames=True)` | that, and the decoded frames                                   |
| `ref[i]`, `ref.frame(i)`               | one frame                                                      |
| `ref[a:b]`, `ref.frames(a, b)`         | frames `a` to `b - 1`, decoded from the keyframe at or before  |
| `ref.load()`, `np.asarray(ref)`        | every frame, cached on the reference                           |

**Fetching many rows.** `fetch1()` and `to_dicts()` (and `fetch(as_dict=True)`)
return one `Mp4Ref` per row and decode nothing. With DataJoint 2.3,
`to_arrays()` and `fetch()`, with or without naming the column, put the column's
values into a NumPy array, and NumPy reads each `Mp4Ref`, as it reads any
`NpyRef`, as an array: every video is downloaded and decoded. `fetch("movie")`
and `to_arrays("movie")` then stack videos of one shape into one (rows, frames,
height, width[, 3]) array. Use `to_dicts()` to keep the references lazy. This is
[datajoint-python#1847](https://github.com/datajoint/datajoint-python/issues/1847).

Grayscale videos are returned as (frames, height, width) from the luma plane,
RGB and remuxed videos as (frames, height, width, 3). Values are `uint8`.

**The stored file.** `file_size`, `read_head`, `open`, and `check` do not need
PyAV. `file_size` comes from the metadata's `size`; for rows written before
version 0.1.0, which can lack it, the store is asked once and the answer kept on
the reference (not written to the metadata). `size_recorded` says which: it is
`False` when the metadata lacks `size`. `ref.size` and `ref.nbytes` keep their
meaning from `NpyRef` and NumPy: the number of decoded values and their bytes.
`read_head` reads a byte range on stores whose file system can (S3, local
folders), so it does not download the file. `open()` returns the store's file
object, to use as a context manager:

```python
with ref.open() as f:
    data = f.read()
```

`check()` reads 64 KiB, and then up to the end of `moov` if that is further
(eight reads at most), and runs `check_mp4` on it: two reads at most for the
files the codec writes. It never asks for more bytes than `file_size`. It raises
`Mp4FormatError`, or `Mp4IncompleteError` for a file that ends before `moov`
does, including one whose boxes claim to run past its end. A missing stored file
raises DataJoint's `MissingExternalFile` from `file_size` (when the metadata
lacks `size`), `read_head`, `open`, `check`, and frame reads.

Reads place each decoded frame by its presentation timestamp, so videos with
B-frames read correctly, and if a seek lands on a keyframe after the first frame
asked for, the read seeks further back. The tests check `frame(i)` and
`frames(a, b)` against PyAV's own full decode of the file, from the first frame
on, not through the codec's reader: for keyframe gaps of up to 250 frames, with
and without B-frames (remuxed, at 30 and 30000/1001 fps, closed and open GOPs),
at the first and last frames, across keyframes, in consecutive chunks of 37,
250, and 251 frames, and in 2-frame reads every 7 frames. The tests check that
each source made with B-frames has them.

#### Stored metadata

The database column holds JSON:

```json
{
  "path": "_schema/my_schema/recording/recording_id=1/movie_x8f2a1.mp4",
  "store": "mystore",
  "size": 1843621,
  "dtype": "uint8",
  "shape": [300, 480, 640],
  "fps": 29.97002997002997,
  "rate": "30000/1001",
  "codec": "h264",
  "profile": "high",
  "pix_fmt": "yuv420p",
  "gop": 30,
  "crf": 18,
  "provenance": "encode",
  "lossless": false,
  "retimed": false,
  "poster": "_schema/my_schema/recording/recording_id=1/movie_x8f2a1.png",
  "poster_frame": 0
}
```

| key                      | meaning                                                                          |
| ------------------------ | -------------------------------------------------------------------------------- |
| `size`                   | the stored MP4 file's length in bytes                                            |
| `rate`                   | the exact frame rate as a fraction                                               |
| `fps`                    | the same rate as a number, for queries                                           |
| `profile`, `pix_fmt`     | as in the file: `high`, `yuv420p` when encoded; the source's when remuxed        |
| `gop`                    | the most frames from one keyframe to the next (or to the end)                    |
| `crf`                    | the x264 constant rate factor; `null` when remuxed                               |
| `provenance`             | `encode` (a `Video`), `remux` (a `VideoFile`), or `transcode` (`transcode=True`) |
| `lossless`               | `true` when the coded frames are the inserted ones, so frames decode identically |
| `retimed`                | `true` when `fps=` gave a rate other than the one the source's timestamps give   |
| `poster`, `poster_frame` | the poster's path and the frame it shows; absent without a poster                |

The frame rate is stored twice: `rate`, the exact fraction, which the reference
reads, and `fps`, the same rate as a float, for queries in SQL. In Python the
rate is `fps` throughout: `Video(fps=...)`, `VideoFile(fps=...)`, and `ref.fps`,
always an exact `Fraction`; `ref.rate` is the same `Fraction`, named after the
metadata key. `ref.metadata` returns a copy of this JSON as it is stored: keys
that were not written are absent from it, not filled in.

Metadata written by development versions before 0.1.0 can lack `size`,
`provenance`, `lossless`, `retimed`, and `poster`; `Mp4Ref` reads it as an
encoded video, not retimed, without a poster, and asks the store for the file's
size when it is needed.

#### Quality

`crf` sets the encoder's average quality, not a bound on any one frame's error,
nor on any one pixel's. Over a video, frame PSNR varies with content and with
where a frame falls between keyframes, and the largest error of a single pixel
can be many times the mean error. To know the error of a stored video, measure
it:

```python
from dj_mp4_codecs import quality

ref.compare(frames)  # decodes the stored video; per-frame PSNR and peak error
quality(frames, decoded).summary()  # psnr_min/mean/max, peak_min/mean/max

# the decoded frames too, from the same single decode
result, decoded = ref.compare(frames, return_frames=True)
```

`quality(original, decoded)` returns a `Quality` with `psnr` (dB per frame, from
the mean squared error, `inf` for an exact frame) and `peak` (the largest
absolute difference in each frame), and `summary()` gives their least, mean, and
greatest values. It is pure NumPy. `ref.compare(original)` decodes the stored
video and returns `quality(original, decoded)`; it does not keep the decoded
frames on the reference (unless `ref.load()` already has), so to compare and
also use the frames, pass `return_frames=True`, which returns
`(quality, decoded)` without decoding twice. After `ref.load()`, `decoded` is
the reference's own decoded frames, as `frames()` and `load()` return them, not
a copy: writing into it changes what the reference returns later. Store frames
whose every value must come back within a bound, or exactly, with `<npy@>`
instead.

The encoder writes no B-frames: every frame between keyframes is a P-frame,
which the tests check from the decoded picture types. It gives keyframes the
quantizer of the frames after them (x264 `ipratio=1.0`; the default, 1.4, gives
keyframes a finer quantizer than the frames that follow). This removes the
quantizer bonus x264 gives keyframes by default; keyframes can still score
somewhat higher, as rate control still favours them on some content. It does not
make every frame equally good: how much frame PSNR varies within a video depends
on its content, and much of that variation is not due to keyframes. Nor is it
better quality at the same size: at the same `crf` it is a slightly different
rate-quality point, with slightly smaller files and a slightly lower mean PSNR.

On recorded videos, compared with `ipratio` 1.4 at the same `crf`, `ipratio` 1.0
narrowed the spread of frame PSNR within each video (max − min) by about 1.6 to
1.9 dB, leaving 2.7 to 5.0 dB; for one kind of content the keyframes still
scored 0.36 to 0.54 dB above the other frames on average. Files were 1.4 to 1.7
% smaller, and the PSNR of each whole video about 0.12 dB lower.

The tables below are **synthetic and illustrative**: they show the effect on
generated content, where the keyframes' share is easy to isolate, and are not a
prediction for any recording; measure your own with `ref.compare`. They were
measured on synthetic 8-bit gray videos of 120 frames at 30 fps, `crf` 18,
keyframes every 30 frames, decoded with PyAV (noise: uniform random values;
smooth: a moving sine wave; smooth+noise: the wave plus Gaussian noise of
standard deviation 6), with x264's default `ipratio` (1.4) and with 1.0, which
the codec uses:

| content      | size    | `ipratio` | PSNR min / mean / max, dB | keyframes − others, dB | peak error min / mean / max | file, KiB |
| ------------ | ------- | --------- | ------------------------- | ---------------------- | --------------------------- | --------- |
| noise        | 126×216 | 1.4       | 31.4 / 31.5 / 34.5        | +2.3                   | 19 / 27.7 / 57              | 1614      |
| noise        | 126×216 | 1.0       | 31.4 / 31.5 / 31.5        | +0.0                   | 25 / 27.9 / 57              | 1608      |
| noise        | 90×160  | 1.4       | 31.4 / 31.5 / 34.6        | +2.3                   | 18 / 26.5 / 38              | 866       |
| noise        | 90×160  | 1.0       | 31.4 / 31.5 / 31.6        | +0.1                   | 24 / 26.7 / 38              | 863       |
| smooth       | 126×216 | 1.4       | 49.2 / 49.7 / 50.1        | +0.1                   | 3 / 3.9 / 5                 | 19        |
| smooth       | 126×216 | 1.0       | 49.1 / 49.5 / 49.8        | −0.2                   | 3 / 4.1 / 5                 | 18        |
| smooth       | 90×160  | 1.4       | 46.7 / 47.5 / 48.7        | +0.9                   | 4 / 5.0 / 7                 | 12        |
| smooth       | 90×160  | 1.0       | 46.2 / 47.2 / 47.8        | +0.5                   | 4 / 5.0 / 7                 | 12        |
| smooth+noise | 126×216 | 1.4       | 36.1 / 36.5 / 39.9        | +2.7                   | 10 / 19.0 / 23              | 515       |
| smooth+noise | 126×216 | 1.0       | 36.0 / 36.4 / 37.0        | +0.6                   | 15 / 19.1 / 24              | 510       |
| smooth+noise | 90×160  | 1.4       | 34.7 / 35.5 / 39.2        | +3.0                   | 12 / 20.7 / 27              | 238       |
| smooth+noise | 90×160  | 1.0       | 34.8 / 35.4 / 36.3        | +0.7                   | 18 / 20.8 / 26              | 235       |

In these synthetic videos every frame is statistically like the others. For the
noisy ones nearly all of the spread of frame PSNR was the keyframes' bonus: it
falls from 3.1 to 4.5 dB to 0.1 to 1.5 dB. The smooth ones keep most of theirs:
0.9 to 2.0 dB becomes 0.7 to 1.6 dB. Recorded videos keep more, as above. Files
are 0.3 to 1.3 % smaller, the mean PSNR is 0 to 0.3 dB lower, and the worst
frame's PSNR changes by −0.5 to +0.1 dB. Peak errors hardly change: they follow
`crf`. For the synthetic 90×160 videos, with `ipratio` 1.0:

| content      | `crf` | PSNR min / mean / max, dB | peak error mean / max | file, KiB |
| ------------ | ----- | ------------------------- | --------------------- | --------- |
| noise        | 1     | 47.2 / 47.3 / 47.4        | 4.0 / 5               | 1683      |
| noise        | 10    | 39.3 / 39.4 / 39.5        | 10.6 / 13             | 1192      |
| noise        | 18    | 31.4 / 31.5 / 31.6        | 26.7 / 38             | 863       |
| noise        | 23    | 26.3 / 26.4 / 26.5        | 47.8 / 57             | 660       |
| smooth+noise | 1     | 50.4 / 50.6 / 50.9        | 3.0 / 3               | 933       |
| smooth+noise | 10    | 43.8 / 44.0 / 44.2        | 6.5 / 9               | 588       |
| smooth+noise | 18    | 34.8 / 35.4 / 36.3        | 20.8 / 26             | 235       |
| smooth+noise | 23    | 32.1 / 32.3 / 32.6        | 25.4 / 33             | 28        |

Noise is the hardest content there is for a video encoder, and recordings with
much sensor noise behave like it: at `crf` 18 a pixel can be off by 20 to 40
levels even though the frame's PSNR is above 30 dB. Even `crf` 1 is not
lossless, since frames are converted to limited-range YUV.

## Checking files: `check_mp4`

```python
from dj_mp4_codecs import check_mp4, Mp4FormatError, Mp4IncompleteError

check_mp4(head)  # bytes: the file, or its first bytes
```

`check_mp4(head)` checks invariants 1 to 7 below from the leading bytes of a
file, as far as they can be seen up to the end of `moov`: of invariant 2, that
`ftyp`, padding, and `moov` come first, not that there is exactly one `mdat`
after it, nor the edit list. It returns `None` when they hold, and raises
`Mp4FormatError` naming the first one that does not, as in
`not a strict <mp4> file: fast start: mdat comes before moov`.

`head` may be a prefix of the file, as long as it reaches the end of the `moov`
box: a few kilobytes plus about 12 bytes per frame for the codec's files. When
it ends before `moov` does, and nothing before that breaks the format, it raises
`Mp4IncompleteError`, a subclass of `Mp4FormatError`, whose `needed` attribute
is the number of leading bytes to read next (the end of `moov` once its header
has been seen). Catch it first:

```python
length = 64 * 1024
while True:
    try:
        check_mp4(read_first_bytes(length))
        break
    except Mp4IncompleteError as error:
        length = max(error.needed, 2 * length)
```

A truncated file raises `Mp4IncompleteError` too. For any other content, garbage
included, `check_mp4` raises nothing but `Mp4FormatError`, which is both a
`ValueError` and a `DataJointError`; it raises `TypeError` only for an argument
that is not bytes-like. It is pure Python and works without PyAV. The codec runs
it on every file before uploading it.

## Output format

Every file the codec writes satisfies these invariants. Each can be checked from
the file's bytes with an ISO base media file format (MP4) box reader; the tests
in `tests/test_format.py` and `tests/test_check.py` do exactly that, and
`check_mp4` checks invariants 1 to 7, but of invariant 2 only the part up to the
end of `moov`.

1. **File type first.** The file starts with an `ftyp` box (bytes 4 to 8 are
   `ftyp`) with major brand `isom` and compatible brands including `avc1`.
2. **Fast start.** There is exactly one `moov` box and one `mdat` box at the top
   level, and `moov` comes before `mdat`, so a player can start before the media
   data has arrived. Only padding (`free`, `skip`, `wide`) may lie between
   `ftyp` and `moov`; the codec writes `ftyp`, `moov`, `free`, `mdat`. The file
   is not fragmented. The track may carry an `edts`/`elst` edit list with one
   entry, which starts at media time 0, or for a remuxed video with B-frames at
   the decoding delay, so that the first frame shown is frame 0.
3. **One video track, no audio.** `moov` holds exactly one `trak`; its `hdlr`
   handler type is `vide`. There is no `soun` track, nor any other track.
4. **H.264.** The track's `stsd` holds exactly one sample entry, `avc1`, whose
   width and height are the frames' width and height, with an `avcC` box of
   configuration version 1.
5. **4:2:0, 8 bits.** The sequence parameter set in `avcC` says 4:2:0 chroma
   (`chroma_format_idc` 1) and 8 bits per luma and chroma sample: the pixel
   format is `yuv420p` (`yuvj420p` for a remuxed full-range source).
6. **Even height and width.** The picture size the SPS gives (after cropping) is
   the sample entry's, and both are even. Any SPS repeated in the stream's
   packets gives the same size, 4:2:0, and 8 bits (the codec checks this when it
   remuxes a file; `check_mp4` does not read the packets).
7. **Constant frame rate.** The `stts` box has exactly one entry: every frame
   lasts the same time, `1 / fps`.

Files encoded by the codec (`provenance` `encode` or `transcode`) also satisfy:

8. **High profile, BT.601.** The `avcC` profile indication is 100 (High). The
   pixel format is `yuv420p`, BT.601 limited range, tagged as such in the H.264
   stream (colour primaries, transfer, and matrix `smpte170m`). Grayscale frames
   are written as the luma plane with neutral chroma.
9. **Regular keyframes, no B-frames.** The `stss` box lists samples 1, 1 +
   `gop`, 1 + 2 × `gop`, …: a keyframe exactly every `gop` frames, and no
   others. Every keyframe is an I-frame and every other frame a P-frame. There
   is no `ctts` box: frames are stored in display order.

Remuxed files keep the source's profile (any 8-bit 4:2:0 H.264 profile, such as
Baseline, Main, or High), color tags, keyframe positions, and B-frames.

Invariants 1 to 7 are what browsers need to play the file natively; invariant 9
bounds a read of one frame of an encoded file to decoding at most `gop` frames.
For a remuxed file, `gop` in the metadata is a guide, not a bound: B-frames and
intra refresh can need some frames, or a keyframe interval, more.

## Known issues

These are in DataJoint, up to version 2.3.7, and affect every codec that stores
files at schema-addressed paths, such as `<npy@>` and `<mp4@>`:

- **Copying rows with `insert` from a query shares the file.**
  `Copy.insert(Source.proj(...))` copies the reference, not the video, so both
  rows point to the source row's file. If the tables are in different schemas,
  deleting the source row and then collecting garbage in its schema deletes the
  file that the copy still needs. To give the copy its own file, fetch the
  reference and insert `VideoFile(data)`, where `data` is the bytes read from
  `ref.open()`. The coded frames are copied unchanged, but the copy is recorded
  as a remux, so a grayscale video is then fetched as RGB
  ([datajoint-python#1846](https://github.com/datajoint/datajoint-python/issues/1846)).
- **`update1` stores the file outside the row's folder.** The new file goes to
  `_schema/{schema}/{table}/{field}_{token}.mp4`, without the primary key. It is
  read and garbage-collected as usual, but is not where the row's key says
  ([datajoint-python#1843](https://github.com/datajoint/datajoint-python/issues/1843)).

## Development

### Setup

```bash
git clone https://github.com/datajoint/dj-mp4-codecs.git
cd dj-mp4-codecs
uv sync --all-extras
```

### Testing

```bash
uv run pytest
```

Run `uv sync --all-extras` first. The format, remux, seek, and `check_mp4` tests
run without Docker; they make their test movies with PyAV. The database tests
start MySQL and a MinIO S3 server in Docker through testcontainers, run against
both a local folder and an S3 bucket, and are skipped when Docker is not
available. Set `MINIO_IMAGE` to use a different MinIO image.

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

Apache License 2.0. Copyright 2026 DataJoint Inc. See
[LICENSE](https://github.com/datajoint/dj-mp4-codecs/blob/main/LICENSE) for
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
