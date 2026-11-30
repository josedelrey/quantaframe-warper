"""One disk-backed analysis session and deterministic preview/export engine."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from io import BytesIO
from itertools import chain, islice
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image

from .backend import CPUBackend, get_backend
from .configuration import Project
from .encoding import ENCODER_OPTIONS, select_encoder
from .flow import FlowGuide
from .frames import read_background, save_gray
from .material import Material
from .motion import place, vector_field
from .paint import ViscousPaint
from .pixels import PixelMemory

_CACHE_WORKERS = 3
LOG = logging.getLogger(__name__)
_PLAYBACK_MAX_EDGE = 960
_PLAYBACK_JPEG_QUALITY = 88
_POINT_TRANSPORTS = {"material": Material, "pixels": PixelMemory, "paint": ViscousPaint}
_POINT_LAYERS = tuple(_POINT_TRANSPORTS.values())
_ROTATION_CODES = {
    90: cv2.ROTATE_90_COUNTERCLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_CLOCKWISE,
}


def _cache_background(path, rgb, playback_size):
    rgb.tofile(path)
    save_gray(path.parent, path.stem, rgb)
    if playback_size is not None:
        preview = cv2.resize(rgb, playback_size, interpolation=cv2.INTER_AREA)
        Image.fromarray(preview).save(
            path.with_suffix(".jpg"), quality=_PLAYBACK_JPEG_QUALITY
        )


@dataclass
class _Replay:
    project: dict | None = None
    frame: int = -1
    layers: dict = field(default_factory=dict)


class Engine:
    """Decode once, analyze a single-reference P stream, replay independent layers.

    Use as a context manager to remove the temporary decoded frames and vectors.
    Sessions are synchronous and must not be accessed concurrently.
    """

    def __init__(
        self,
        video,
        *,
        progress=None,
        playback=False,
        frame_limit=None,
        seconds=None,
        optical_flow=True,
        cache_dir=None,
        backend=None,
    ):
        if frame_limit is not None and (
            type(frame_limit) is not int or frame_limit < 1
        ):
            raise ValueError("Frame limit must be a positive integer")
        if seconds is not None and (not 0 < seconds < float("inf")):
            raise ValueError("Seconds must be positive and finite")
        self.video = Path(video).resolve()
        self._temp = None
        self._replay = _Replay()
        self._playback_replay = _Replay()
        self._playback_size = None
        try:
            self._backend_mode = backend or os.environ.get(
                "QUANTAFRAME_BACKEND", "auto"
            )
            self._backend = get_backend(self._backend_mode)
            callback = progress or (lambda phase, index: None)
            identity = self._cache_identity(playback, frame_limit, seconds)
            cache_path = None
            if cache_dir is not None:
                cache_dir = Path(cache_dir).expanduser()
                try:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                except OSError:
                    cache_dir = None
                if cache_dir is not None:
                    key = hashlib.sha256(
                        json.dumps(identity, sort_keys=True).encode()
                    ).hexdigest()
                    cache_path = cache_dir / key
            if cache_path is not None and self._load_cache(cache_path, identity):
                self.root = cache_path
                callback("cache", self.count)
            else:
                if cache_path is not None and cache_path.exists():
                    shutil.rmtree(cache_path)
                self._temp = tempfile.TemporaryDirectory(
                    prefix="quantaframe-", dir=cache_dir
                )
                self.root = Path(self._temp.name)
                self._prepare(callback, playback, frame_limit, seconds)
                if cache_path is not None and identity == self._cache_identity(
                    playback, frame_limit, seconds
                ):
                    self._write_cache(identity)
                    try:
                        os.rename(self.root, cache_path)
                    except OSError:
                        # Another session may have published the same entry.
                        if not cache_path.exists():
                            raise
                    else:
                        self.root = cache_path
            self._flow = (
                FlowGuide(self.root, self.width, self.height) if optical_flow else None
            )
        except BaseException:
            self.close()
            raise

    def _cache_identity(self, playback, frame_limit, seconds):
        stat = self.video.stat()
        return dict(
            version=1,
            path=str(self.video),
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            ctime_ns=stat.st_ctime_ns,
            playback=playback,
            playback_edge=_PLAYBACK_MAX_EDGE,
            playback_quality=_PLAYBACK_JPEG_QUALITY,
            frame_limit=frame_limit,
            seconds=seconds,
        )

    def _write_cache(self, identity):
        data = dict(
            identity=identity,
            width=self.width,
            height=self.height,
            count=self.count,
            vector_count=self.vector_count,
            fps=str(self.fps),
            time_base=str(self.time_base),
            timestamps=[str(t) for t in self.timestamps],
            frame_durations=[str(t) for t in self.frame_durations],
            playback_size=self._playback_size,
        )
        (self.root / "metadata.json").write_text(json.dumps(data), encoding="utf-8")

    def _load_cache(self, path, identity):
        try:
            data = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
            if data["identity"] != identity or data["count"] < 1:
                return False
            count = data["count"]
            if not all(
                (path / f"{i}.npy").is_file()
                and (
                    (path / f"{i}.rgb").is_file()
                    and (path / f"{i}.rgb").stat().st_size
                    == data["width"] * data["height"] * 3
                    or (path / f"{i}.png").is_file()
                )
                and (not identity["playback"] or (path / f"{i}.jpg").is_file())
                for i in range(count)
            ):
                return False
            self.width, self.height = data["width"], data["height"]
            self.count, self.vector_count = count, data["vector_count"]
            self.fps, self.time_base = (
                Fraction(data["fps"]),
                Fraction(data["time_base"]),
            )
            self.timestamps = [Fraction(t) for t in data["timestamps"]]
            self.frame_durations = [Fraction(t) for t in data["frame_durations"]]
            self._playback_size = (
                tuple(data["playback_size"]) if data["playback_size"] else None
            )
            return len(self.timestamps) == len(self.frame_durations) == count
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
            return False

    def _prepare(self, progress, playback, frame_limit, seconds):
        proxy = self.root / "analysis.mp4"
        self.count = 0
        with (
            av.open(str(self.video)) as source,
            av.open(str(proxy), "w") as output,
            ThreadPoolExecutor(max_workers=_CACHE_WORKERS) as cache,
        ):
            if not source.streams.video:
                raise ValueError("Input contains no video stream")
            stream = source.streams.video[0]
            stream.codec_context.thread_type = "AUTO"
            stream.codec_context.thread_count = min(8, os.cpu_count() or 1)
            self.fps = Fraction(stream.average_rate or 30)
            if self.fps <= 0:
                raise ValueError("Invalid source frame rate")
            source_size = (stream.width, stream.height)
            frames = source.decode(stream)
            first = next(frames, None)
            if first is None:
                raise ValueError("Video has no decoded frames")
            rotation = first.rotation
            if rotation % 90:
                raise ValueError("Only right-angle video rotation is supported")
            rotation_code = _ROTATION_CODES.get(rotation % 360)
            self.width, self.height = source_size
            if rotation % 180:
                self.width, self.height = self.height, self.width
            self.time_base = stream.time_base or Fraction(1, 90000)
            self.timestamps = []
            self.frame_durations = []
            source_count = stream.frames or 0
            if source_count and frame_limit is not None:
                source_count = min(source_count, frame_limit)
            progress("source_frames", source_count)
            if self.width % 2 or self.height % 2:
                raise ValueError("MVP requires even video width and height")
            if stream.sample_aspect_ratio not in (None, Fraction(1)):
                raise ValueError("MVP requires square pixels")
            if playback:
                scale = min(1, _PLAYBACK_MAX_EDGE / max(self.width, self.height))
                self._playback_size = (
                    max(1, round(self.width * scale)),
                    max(1, round(self.height * scale)),
                )
            encoder = output.add_stream("libx264", rate=self.fps)
            encoder.width, encoder.height = self.width, self.height
            encoder.pix_fmt = "yuv420p"
            encoder.options = {
                "preset": "medium",
                "crf": "18",
                "x264-params": "bframes=0:ref=1:scenecut=0:keyint=1000000:weightp=0",
            }
            first_time = None
            pending_cache = deque()
            for index, frame in enumerate(islice(chain((first,), frames), frame_limit)):
                if (
                    frame.width,
                    frame.height,
                ) != source_size or frame.rotation != rotation:
                    raise ValueError(
                        "Variable frame dimensions or orientation are unsupported"
                    )
                if frame.interlaced_frame:
                    raise ValueError("Deinterlace input to progressive video first")
                if frame.pts is not None and frame.time_base is not None:
                    timestamp = frame.pts * frame.time_base
                    if first_time is None:
                        first_time = timestamp
                    timestamp -= first_time
                else:
                    timestamp = (
                        self.timestamps[-1] + 1 / self.fps if index else Fraction(0)
                    )
                if self.timestamps and timestamp <= self.timestamps[-1]:
                    raise ValueError(
                        "Video timestamps must increase in presentation order"
                    )
                if seconds is not None and timestamp >= seconds:
                    break
                self.timestamps.append(timestamp)
                self.frame_durations.append(
                    frame.duration * frame.time_base
                    if frame.duration and frame.time_base
                    else 1 / self.fps
                )
                rgb = frame.to_ndarray(format="rgb24")
                if rotation_code is not None:
                    rgb = cv2.rotate(rgb, rotation_code)
                pending_cache.append(
                    cache.submit(
                        _cache_background,
                        self.root / f"{index}.rgb",
                        rgb,
                        self._playback_size,
                    )
                )
                analysis = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                analysis.pts = index
                analysis.time_base = 1 / self.fps
                for packet in encoder.encode(analysis):
                    output.mux(packet)
                # Bound the number of full-resolution RGB frames held by the cache.
                if len(pending_cache) == _CACHE_WORKERS:
                    pending_cache.popleft().result()
                    self.count += 1
                    progress("decode", self.count)
            for saved in pending_cache:
                saved.result()
                self.count += 1
                progress("decode", self.count)
            for packet in encoder.encode():
                output.mux(packet)
        for index in range(self.count - 1):
            self.frame_durations[index] = (
                self.timestamps[index + 1] - self.timestamps[index]
            )
        self.vector_count = 0
        decoded = 0
        with av.open(str(proxy)) as source:
            stream = source.streams.video[0]
            stream.codec_context.options = {"flags2": "+export_mvs"}
            for index, frame in enumerate(source.decode(stream)):
                if frame.pict_type not in (
                    av.video.frame.PictureType.I,
                    av.video.frame.PictureType.P,
                ):
                    raise ValueError("Analysis encoder violated the P-only contract")
                side = frame.side_data.get("MOTION_VECTORS")
                vectors = side.to_ndarray() if side is not None else []
                self.vector_count += len(vectors)
                # Persist sparse codec blocks rather than dense full-frame fields.
                np.save(self.root / f"{index}.npy", vectors, allow_pickle=False)
                decoded += 1
                progress("vectors", decoded)
        if decoded != self.count:
            raise ValueError("Analysis frame count differs from source")
        if self.count > 1 and not self.vector_count:
            raise ValueError("Decoder exported no motion vectors")

    @property
    def backend(self):
        return self._backend.name

    def set_backend(self, mode):
        """Change rendering backends while keeping the prepared video and flow cache."""
        if mode != self.backend:
            backend = get_backend(mode)
            self._clear_replays()
            self._backend = backend
        self._backend_mode = mode

    def _clear_replays(self):
        self._replay = _Replay()
        self._playback_replay = _Replay()
        if self._backend.is_cuda:
            self._backend.cp.get_default_memory_pool().free_all_blocks()

    @property
    def info(self):
        return dict(
            width=self.width,
            height=self.height,
            frames=self.count,
            fps=float(self.fps),
            timestamps=[float(t) for t in self.timestamps],
            vectors=self.vector_count,
            analysis="H.264 P-only, one reference, CRF 18",
            backend=self.backend,
        )

    def render(self, project: Project, frame: int):
        """Return RGB uint8 pixels. Frame indexes are zero based and in display order."""
        try:
            return self._render(project, frame)
        except self._backend.errors as error:
            self._fallback_backend(error)
            return self._render(project, frame)

    def _fallback_backend(self, error):
        if self._backend_mode != "auto":
            raise error
        LOG.warning("CUDA rendering failed, rebuilding on CPU: %s", error)
        self._backend = CPUBackend()
        self._replay = _Replay()
        self._playback_replay = _Replay()

    def _render(self, project, frame):
        layers = self._advance_layers(
            project, frame, self._replay, (self.width, self.height)
        )
        background = read_background(self.root, frame, self.width, self.height)
        if not layers:
            return background
        return self._backend.composite(background, layers)

    def playback_frame(self, project: Project, frame: int) -> bytes:
        """Return a bounded JPEG using a separate, scaled replay for playback."""
        try:
            return self._playback_frame(project, frame)
        except self._backend.errors as error:
            self._fallback_backend(error)
            return self._playback_frame(project, frame)

    def _playback_frame(self, project, frame):
        if self._playback_size is None:
            raise ValueError("Engine was opened without a playback cache")
        layers = self._advance_layers(
            project,
            frame,
            self._playback_replay,
            self._playback_size,
            use_flow=False,
            backend=self._backend,
        )
        path = self.root / f"{frame}.jpg"
        if not layers:
            return path.read_bytes()
        with Image.open(path) as image:
            pixels = self._backend.composite(np.asarray(image), layers)
        buffer = BytesIO()
        Image.fromarray(pixels).save(
            buffer, format="JPEG", quality=_PLAYBACK_JPEG_QUALITY
        )
        return buffer.getvalue()

    def _motion_field(self, index, size, *, use_flow=True, backend=None):
        if use_flow and self._flow is not None:
            return self._flow.motion_field(index, size, backend=backend)
        width, height = size
        scale = (width / self.width, height / self.height)
        vectors = np.load(self.root / f"{index}.npy", allow_pickle=False)
        if backend is not None and backend.is_cuda:
            return backend.motion_field(vectors, (self.width, self.height), size)
        return vector_field(vectors, width, height, scale)

    def _advance_layers(
        self, project, frame, replay, size, *, use_flow=True, backend=None
    ):
        backend = backend or self._backend
        if Path(project.video).resolve() != self.video:
            raise ValueError("Project video differs from this engine session")
        if type(frame) is not int or not 0 <= frame < self.count:
            raise ValueError("Frame outside video")
        if any(p.start >= self.count for p in project.placements):
            raise ValueError("Placement starts outside video")
        if not project.placements:
            return []
        signature = project.to_dict()
        if signature != replay.project or frame < replay.frame:
            for p in project.placements:
                if p.start <= frame:
                    with Image.open(project.assets[p.asset]) as asset:
                        if asset.format != "PNG":
                            raise ValueError("Assets must be PNG images")
            replay.layers.clear()
            replay.frame = min(p.start for p in project.placements) - 1
        # A replay that fails mid-frame must be rebuilt on the next request.
        replay.project = None
        width, height = size
        pixel_scale = (width / self.width, height / self.height)
        for index in range(replay.frame + 1, frame + 1):
            field = None
            for key, p in enumerate(project.placements):
                if index == p.start:
                    transport = _POINT_TRANSPORTS.get(p.transport)
                    if transport is not None:
                        replay.layers[key] = transport(
                            project.assets[p.asset],
                            p,
                            size,
                            pixel_scale,
                            backend=backend,
                        )
                    else:
                        replay.layers[key] = backend.upload(
                            place(
                                project.assets[p.asset], p, width, height, pixel_scale
                            )
                        )
                elif p.start < index < p.start + p.duration:
                    if p.strength == 0:
                        continue
                    if field is None:
                        field = self._motion_field(
                            index, size, use_flow=use_flow, backend=backend
                        )
                    layer = replay.layers[key]
                    if isinstance(layer, _POINT_LAYERS):
                        layer.advance(field, p.strength)
                    else:
                        replay.layers[key] = backend.warp(layer, field, p.strength)
                elif index >= p.start + p.duration:
                    replay.layers.pop(key, None)
        replay.frame = frame
        replay.project = signature
        return [
            self._adjust_layer(
                layer.render() if isinstance(layer, _POINT_LAYERS) else layer,
                project.placements[k], backend,
            )
            for k in sorted(replay.layers)
            for layer in (replay.layers[k],)
        ]

    @staticmethod
    def _adjust_layer(layer, placement, backend):
        if (placement.brightness, placement.contrast, placement.saturation,
                placement.hue, placement.opacity) == (0, 1, 1, 0, 1):
            return layer
        xp = backend.cp if backend.is_cuda else np
        alpha = layer[..., 3:4]
        rgb = layer[..., :3] / xp.maximum(alpha, 1e-8)
        if placement.hue:
            angle = np.deg2rad(placement.hue)
            c, s = np.cos(angle), np.sin(angle)
            diagonal = np.float32((1 + 2 * c) / 3)
            off_diagonal = (1 - c) / 3
            positive = np.float32(off_diagonal + s / np.sqrt(3))
            negative = np.float32(off_diagonal - s / np.sqrt(3))
            red, green, blue = (rgb[..., i] for i in range(3))
            rgb = xp.stack(
                (
                    diagonal * red + negative * green + positive * blue,
                    positive * red + diagonal * green + negative * blue,
                    negative * red + positive * green + diagonal * blue,
                ),
                axis=-1,
            )
        luminance = rgb[..., 0:1] * .2126 + rgb[..., 1:2] * .7152 + rgb[..., 2:3] * .0722
        rgb = luminance + (rgb - luminance) * placement.saturation
        rgb = xp.clip((rgb - .5) * placement.contrast + .5 + placement.brightness, 0, 1)
        result = xp.empty_like(layer)
        result[..., 3:4] = alpha * placement.opacity
        result[..., :3] = rgb * result[..., 3:4]
        return result

    def hit_test(self, project, frame, x, y):
        self._advance_layers(project, frame, self._replay, (self.width, self.height))
        if not (0 <= x < self.width and 0 <= y < self.height):
            return None
        for key in sorted(self._replay.layers, reverse=True):
            layer = self._replay.layers[key]
            pixels = layer.render() if isinstance(layer, _POINT_LAYERS) else layer
            alpha = pixels[int(y), int(x), 3]
            if float(alpha) * project.placements[key].opacity > 0.01:
                return key
        return None

    def export(self, project, output, *, progress=None, encoder=None):
        """Export silent H.264 MP4 atomically. The source is never overwritten."""
        output = Path(output).resolve()
        if output.suffix.lower() != ".mp4":
            raise ValueError("Export path must end in .mp4")
        inputs = [self.video, *(Path(p).resolve() for p in project.assets.values())]
        if output in inputs:
            raise ValueError("Export cannot overwrite project inputs")
        selected_encoder = select_encoder(
            encoder or os.environ.get("QUANTAFRAME_ENCODER", "auto"),
            self.width,
            self.height,
            self.fps,
            self.time_base,
        )
        LOG.info(
            "Export using %s rendering and %s encoding",
            self._backend.name,
            selected_encoder,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=output.parent, suffix=".mp4", delete=False
        ) as tmp:
            temporary = Path(tmp.name)
        try:
            with av.open(
                str(temporary), "w", options={"movflags": "+faststart"}
            ) as container:
                stream = container.add_stream(selected_encoder, rate=self.fps)
                stream.width, stream.height = self.width, self.height
                stream.pix_fmt = "yuv420p"
                stream.time_base = self.time_base
                stream.codec_context.time_base = self.time_base
                duration_by_time = dict(zip(self.timestamps, self.frame_durations))

                def mux(packet):
                    duration = duration_by_time.get(packet.pts * packet.time_base)
                    if duration is not None:
                        packet.duration = round(duration / packet.time_base)
                    container.mux(packet)

                stream.options = ENCODER_OPTIONS[selected_encoder].copy()
                # One render worker owns replay state. At most one next RGB frame
                # is prepared while the current frame is converted and encoded.
                with ThreadPoolExecutor(max_workers=1) as renderer:
                    pending = renderer.submit(self.render, project, 0)
                    for index in range(self.count):
                        pixels = pending.result()
                        if index + 1 < self.count:
                            pending = renderer.submit(self.render, project, index + 1)
                        frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                        frame.pts = round(self.timestamps[index] / self.time_base)
                        frame.time_base = self.time_base
                        for packet in stream.encode(frame):
                            mux(packet)
                        if progress:
                            progress("export", index + 1)
                for packet in stream.encode():
                    mux(packet)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)

    def close(self):
        self._replay.layers.clear()
        self._playback_replay.layers.clear()
        if hasattr(self, "_backend") and self._backend.is_cuda:
            self._backend.cp.get_default_memory_pool().free_all_blocks()
        if self._temp is not None:
            self._temp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
