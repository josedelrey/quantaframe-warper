# quantaframe-warper

Experimental video editor that deforms independent PNG layers with decoded codec
motion vectors assisted by dense optical flow. Different blocks of one PNG can
move in opposite directions,
shear, duplicate or disappear. The RGBA mask follows the same deformation as the
color. The background uses the original decoded video frames.

This MVP provides a Python API, a video inspection CLI and an Electron workbench sharing
one Python engine. Dense DIS optical flow fills missing codec motion by default.

## Run the desktop editor

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), Node.js 22.12+ and npm.
The PyAV wheel supplies FFmpeg libraries and libx264 on the tested Linux setup.
A separate `ffmpeg` executable is unnecessary for normal operation.

```bash
uv sync
npm ci --prefix desktop
npm start --prefix desktop
```

On systems with a compatible NVIDIA driver, install the optional CUDA backend
with `uv sync --extra gpu`, then start the editor as usual. The **Backend** menu
defaults to GPU when CUDA is available. Switch to CPU or back to GPU during the
session without reanalyzing the video. CUDA accelerates playback, seeking and
rendering for all three transports. CPU mode exports with libx264. GPU mode
uses NVIDIA NVENC when supported and falls back to libx264 for encoding otherwise.
Import uses a lossless frame cache and CPU codec analysis. DIS optical flow
also runs on the CPU and is reused across exports.

To start the editor in CPU mode, launch with
`QUANTAFRAME_BACKEND=cpu npm start --prefix desktop`.
The Python API also accepts `backend="cpu"` or `backend="cuda"` on `Engine`,
and `encoder="libx264"` or `encoder="h264_nvenc"` on `export`.

On Linux, if startup aborts with a `chrome-sandbox` ownership or mode error,
use this explicit development fallback:

```bash
npm run start:unsandboxed --prefix desktop
```

This disables Chromium's process sandbox for this application launch. Use it only
for local development with trusted media. The normal `start` command keeps
sandboxing enabled. No root permissions or system configuration changes are
needed for the fallback. See [Electron's sandbox documentation](https://www.electronjs.org/docs/latest/tutorial/sandbox)
for the implications of `--no-sandbox`.

1. Import a short video. Initial preparation decodes the entire clip and builds
   the codec analysis stream. Loading progress appears over the preview. A 4K
   phone clip can take several minutes to prepare.
2. Import PNGs or add sticker folders. Expand the folder tree and drag a PNG onto
   the video, then scrub to the desired starting frame. Folder roots persist between launches.
3. Drag an asset from the left panel onto the video. The drop position is its center.
4. Drag the selected layer’s box to move it, its corners to scale, or its top
   handle to rotate. Numeric controls provide precise transforms.
5. Play or scrub forward to see the deformation. Select a layer in the left panel
   to return to its start frame. Editing a transform also returns to that frame.
6. Adjust motion strength and duration, then export an MP4. Export progress appears below the preview.

Frame indexes start at zero. Left and right arrows step one frame. Duration includes
the placement frame and the layer disappears at `start + duration`. Layers composite
in list order, with the top row drawn on top. Shift-click selects a range of layers.
Control-click or Command-click toggles individual layers. Drag layers to reorder
the selection. Use the X to remove a layer or Delete to remove selected layers. Click a visible sticker in the preview to select it at the
current frame. Positive rotation is clockwise.
Strength 1 applies the full hybrid displacement, 0 freezes the layer, and negative
values reverse displacement. Higher strengths amplify block artifacts.

Each layer has independent brightness, contrast, saturation, hue and opacity controls
in the left panel. Numeric settings also have sliders and editable values.
Apply settings to all layers copies transport, motion and material settings from
the selected layer. Timing, transforms and color remain independent.

Use Save project and Open project to restore the video, layers, settings and playhead.
Project files reference the original video and PNG paths, so keep those files in
place when reopening a project. Sticker folder roots are application preferences
and are independent of project files.

New desktop placements use **Cloth** under **Material memory**. A persistent mesh
keeps the original PNG texture through compression and overlapping folds. Motion
reversal can expose hidden colors again. **Shape recovery** (0 to 1, default 0.15)
adds soft neighbor constraints that smooth local distortion while following the
overall compression and rotation. Set it to 0 for minimal recovery. A small minimum
edge spacing remains to help collapsed regions unfold.

Choose **Viscous paint** under **Material memory** for a fluid effect. Nearby
particles share motion and can overlap or separate while retaining their original
PNG colors. Adjust these settings while viewing a later frame to see the effect:

| Control | Default | Higher values |
| --- | --- | --- |
| Viscosity | 0.55 | Nearby paint moves together more strongly. |
| Cohesion | 0.25 | Loose paint gathers more readily into connected streaks. |
| Inertia | 0.20 | Paint carries more momentum and changes direction more slowly. |
| Particle layers | 1 | Adds subpixel copies that can separate and fill gaps. |
| Shape recovery | 0 | Paint drifts toward its original arrangement when the video motion allows it. |

The fluid controls range from 0 to 1. Particle layers ranges from 1 to 8.
Copies stay hidden while they occupy the same output pixel as their original.
More layers increase processing time and memory. Paint is a 2D effect driven by video motion.
Each nontransparent PNG pixel keeps its own particle and color. Moved particles
occupy one output pixel each. **Coverage** offers two options. **Particles only**
shows the original sparse result. **Motion fill** also carries a nearest-neighbor
coverage image along the video motion to fill gaps, with particles drawn on top.
The coverage follows the video field, while viscosity, cohesion, inertia and shape
recovery affect the particles. Large PNGs require more processing and memory.

Select **Pixel memory** to move each nontransparent PNG pixel as an independent
point. Overlapping points keep their colors and subpixel positions. The point
from the leading side of the original placement is drawn, based on the layer's
direction of motion. Hidden points can reappear when motion separates them.
Pixel memory uses the same pull field as Original warp to carry forward coverage
with one nearest color per screen pixel. Tracked points draw over that coverage
in overlap order. This covers many gaps during expansion while keeping the
hidden points independent.
Cloth and Viscous paint have independent Shape recovery settings.

Select **Original warp** to use the previous cumulative raster effect.

All transports use codec-only guidance during playback and hybrid optical-flow
guidance when seeking, editing and exporting. The memory modes draw original
PNG colors. PNG transparency blends with the background, and JPEG playback and
MP4 encoding can introduce color changes. Cloth and Pixel memory estimate overlap
order from motion direction, so visibility can change abruptly. Shape recovery
can resist a real compression or cause drift.

The desktop starts the repository's `.venv` Python directly. Set
`QUANTAFRAME_PYTHON` to override the interpreter. For a browser fallback, run
`uv run quantaframe-warper ui` and open the token-bearing URL printed to stdout.
The browser fallback uses local path prompts instead of native file dialogs.

### Development logs

Both desktop launch commands send logs to the terminal automatically during
source development. Prefixes identify each layer:

- `[electron:main]`: startup, backend lifecycle, preload and window failures.
- `[electron:renderer]`: UI status, console messages at every severity, uncaught
  errors and rejected promises, with source locations.
- `[python]`: unbuffered backend stdout and stderr, import/export progress and
  exception tracebacks. The private startup handshake is consumed by Electron.

Session tokens are redacted from forwarded output. Request bodies and preview
image data are not logged. Set `QUANTAFRAME_LOG_LEVEL=DEBUG` to include Python HTTP
request diagnostics, which omit URL query strings:

```bash
QUANTAFRAME_LOG_LEVEL=DEBUG npm run start:unsandboxed --prefix desktop
```

## Reproducible experiment

```bash
uv run python scripts/make_demo.py
```

Import `outputs/demo/motion.mp4` and `outputs/demo/eye.png` in the editor. The generated video has upper and
lower regions moving in opposite directions. A single transparent eye straddles
the boundary, so it splits into independently moving regions as playback advances.
All generated media stays in ignored `outputs/`.

## CLI

```bash
uv run quantaframe-warper inspect local_inputs/video.mp4
```

## Python API

```python
from quantaframe_warper import Engine, Placement, Project

project = Project(
    video="local_inputs/video.mp4",
    assets={"eye": "local_inputs/eye.png"},
    placements=(Placement("eye", start=24, duration=120,
                          x=320, y=240, scale=0.75, rotation=15, strength=1),),
)
with Engine(project.video) as engine:
    print(engine.info)
    rgb = engine.render(project, 40)  # RGB uint8 NumPy array
    engine.export(project, "outputs/warped.mp4")
```

The Python API keeps the original warp by default. Pass `transport="material"`
for Cloth, `transport="paint"` for Viscous paint, or `transport="pixels"` for
Pixel memory to a `Placement`. Paint accepts `viscosity`, `cohesion`, `inertia`
and `paint_recovery`, plus the integer `paint_layers` from 1 to 8. Set `paint_coverage="motion"` for motion fill. The default
`"particles"` retains the original paint rendering.
Set `recovery` to adjust shape recovery in Material memory.

`Engine(..., progress=callback)` and
`engine.export(..., progress=callback)` report `(phase, completed_frames)`.
The initial `source_frames` callback reports the estimated total instead of a
completed count. `engine.info["timestamps"]` contains presentation times in seconds
relative to the first decoded frame.
An engine is synchronous. Use a context manager and serialize calls to each
session. Assets are assumed unchanged during a session.

## Motion-vector decisions

FFmpeg's [`AVMotionVector`](https://ffmpeg.org/doxygen/trunk/structAVMotionVector.html)
exports block sizes, destination coordinates and fractional displacements. The
reference coordinate is `destination + motion / motion_scale`. Its `source` field
identifies past/future direction, while the exact reference-frame identity is
explicitly absent. Treating all such vectors as previous-frame motion would give
incorrect results on arbitrary B-frames and multi-reference P-frames.

For a reliable first experiment, every input is decoded in presentation order and
encoded into a temporary **H.264 P-only analysis stream with one reference**.
Right-angle display rotation is applied to both background and analysis frames.
Every input frame retains its index, and original presentation timestamps are
preserved for playback and export, including variable-frame-rate phone video.
The encoder uses CRF 18, disables scene-cut keyframes and weighted prediction, and
uses a long GOP. PyAV enables `flags2=+export_mvs` before decoding that stream and
reads the actual motion-vector side data. See [FFmpeg encoder options](https://ffmpeg.org/ffmpeg-codecs.html#libx264_002c-libx264rgb)
and [PyAV side data](https://pyav.basswood.io/docs/17.0/api/sidedata.html).

**These are vectors from the analysis encode, not the input bitstream's original
vectors.** Input B-frames are supported through display-order decoding and this
normalization. Native arbitrary-reference vector propagation is deliberately not
implemented. It would require additional codec-specific reference metadata that
the public side-data interface does not expose.

Each codec block supplies a destination-to-previous-frame pull map. Original warp
samples the previous layer's premultiplied RGBA channels through it using bilinear
interpolation and transparent borders. The memory transports invert the map
locally to advance their points. Missing codec blocks use dense DIS optical flow computed
from the original upright frames at up to 960 pixels on the longest edge.
A forward/backward consistency check accepts estimates with a round-trip error
of at most one analysis pixel. Explicit zero codec vectors retain zero movement.
Missing blocks with rejected flow still hold, so residues can remain near
disocclusions or scene changes.
Flow is computed on demand and cached for full-resolution
rendering and export. Playback uses codec vectors alone for speed, so its warping
can differ from the export. The first flow pass costs more processing time and the cache
uses additional disk space. Use `Engine(video, optical_flow=False)` for the
codec-only baseline. With Original warp, overlapping pull regions can
copy pixels and divergent regions can tear holes. Repeated interpolation gradually
softens detail. These artifacts are part of the experiment.

## Architecture and limitations

Following Luma Fattal's basic structure, `src/quantaframe_warper/` contains the
configuration, engine, CLI and UI server. `desktop/` hosts a small Electron shell.
By default, a sandboxed renderer calls an authenticated loopback Python HTTP server, and a
narrow preload bridge opens native file dialogs. The canvas displays frames rendered
by Python. Seeking, editing and export use the full-resolution `Engine.render()` path.

- The desktop retains decoded RGB frames, sparse vectors and flow data across
  sessions. Uncompressed RGB avoids repeated PNG coding and uses about 25 MB per
  4K frame. Existing PNG caches can be reused without analyzing the video again.
  Delete `~/.cache/quantaframe-warper` (or
  `quantaframe-warper` under `XDG_CACHE_HOME`) to reclaim it. Changed source
  files are analyzed again. The Python API uses temporary storage unless a
  `cache_dir` is supplied to `Engine`.
- Playback uses cached JPEG backgrounds and propagates layers on a preview
  grid capped at 960 pixels on the longest edge. It follows the source timestamps
  and can skip drawing frames when rendering falls behind. Layer propagation
  still runs through each intermediate frame. Pausing keeps the last displayed
  preview until you seek or edit. Backward seeks and edits replay propagation
  from the earliest placement. There are no persistent checkpoints yet.
- The MVP accepts even-sized, square-pixel video with increasing presentation
  timestamps. Constant and variable frame rates and right-angle display rotation
  are supported. Variable dimensions or orientation and interlacing are rejected.
  The first video stream is used. HDR and color-managed workflows are not supported.
- Export is **silent H.264 MP4**, re-encoded at CRF 18. The source file is never
  modified. Original decoded backgrounds are preserved before compositing, but
  RGB conversion and output encoding can change final pixel values.
- Preparation and export block other engine operations. Import runs in a
  background job with a visible phase and frame counter. Export reports a busy
  state. There is no cancellation control yet.
- Edits are static initial transforms. There are no transform keyframes, undo,
  occlusion handling, audio preview or conventional tracking controls.
- Native desktop verification has covered headless Linux. Other platforms and
  physical mouse/trackpad interactions need further testing.

## Verification

```bash
uv run pytest
uv run ruff check src tests scripts
npm test --prefix desktop
uv run python scripts/make_demo.py
# Linux headless integration, after npm ci:
desktop/node_modules/.bin/electron tests/desktop-smoke.cjs --no-sandbox \
  --ozone-platform=headless --ozone-override-screen-size=1600,1000
```

Tests cover codec vector sign and fractional precision, independent deformation
of opposing regions, premultiplied alpha, input B-frame handling, deterministic
seeks, layer expiration, settings validation, preview/export agreement, session cleanup,
authenticated UI transport, rotated VFR import and export timing, and pollable
import progress with failure recovery. The Electron smoke uses generated inputs to
exercise visible import errors and retry, playback with a delayed frame, the editor
controls and export. It writes a screenshot and output
under `outputs/demo/`. The headless test and the explicit `start:unsandboxed`
development fallback disable Chromium's process sandbox. Normal desktop startup
uses Electron's renderer sandbox.

Project code is MIT licensed. Dependencies retain their own licenses, including
FFmpeg and libx264. There are no bundled application releases in this source MVP.
