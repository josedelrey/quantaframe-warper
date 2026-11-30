"""Numerical parity and real GPU integration when CUDA is available."""

import os
from dataclasses import replace
from fractions import Fraction
from io import BytesIO
from types import SimpleNamespace

import av
import cv2
import numpy as np
import pytest
from PIL import Image

from quantaframe_warper import Engine, Placement, Project
from quantaframe_warper import backend as backend_module
from quantaframe_warper import encoding as encoding_module
from quantaframe_warper.backend import CPUBackend, CUDABackend, CUDAField, get_backend
from quantaframe_warper.encoding import select_encoder
from quantaframe_warper.flow import merge_fields
from quantaframe_warper.material import Material, advance_points
from quantaframe_warper.motion import composite, vector_field, warp
from quantaframe_warper.pixels import PixelMemory

VECTOR_DTYPE = [
    ("source", "i4"),
    ("w", "u1"),
    ("h", "u1"),
    ("dst_x", "i2"),
    ("dst_y", "i2"),
    ("motion_x", "i4"),
    ("motion_y", "i4"),
    ("motion_scale", "u2"),
]


@pytest.fixture(scope="module")
def cuda():
    try:
        return CUDABackend()
    except Exception as error:
        if os.environ.get("QUANTAFRAME_REQUIRE_CUDA") == "1":
            pytest.fail(f"CUDA was required: {error}")
        pytest.skip(f"CUDA unavailable: {error}")


def test_cpu_fallback_and_explicit_cuda_failure(monkeypatch):
    def unavailable():
        raise RuntimeError("No device")

    monkeypatch.setattr(backend_module, "CUDABackend", unavailable)
    assert get_backend("auto").name == "cpu"
    assert get_backend("cpu").name == "cpu"
    with pytest.raises(RuntimeError, match="CUDA backend unavailable"):
        get_backend("cuda")
    with pytest.raises(ValueError, match="Backend"):
        get_backend("invalid")


def test_auto_render_recovers_from_device_error(media, monkeypatch):
    video, asset = media
    project = Project(str(video), {"red": str(asset)}, (Placement("red", x=32, y=32),))

    class DeviceError(Exception):
        pass

    def fail_composite(*args):
        raise DeviceError("Simulated device failure")

    with Engine(video, backend="cpu") as reference:
        expected = reference.render(project, 5)
    with Engine(video, backend="cpu") as engine:
        engine._backend_mode = "auto"
        monkeypatch.setattr(engine._backend, "errors", (DeviceError,))
        monkeypatch.setattr(engine._backend, "composite", fail_composite)
        np.testing.assert_array_equal(engine.render(project, 5), expected)
        np.testing.assert_array_equal(engine.render(project, 5), expected)


def test_nvenc_probe_failure_falls_back_before_export(monkeypatch):
    def unavailable(*args):
        raise RuntimeError("Unsupported device")

    monkeypatch.setattr(
        encoding_module,
        "av",
        SimpleNamespace(CodecContext=SimpleNamespace(create=unavailable)),
    )
    select_encoder.cache_clear()
    args = (192, 128, Fraction(24), Fraction(1, 24000))
    assert select_encoder("auto", *args) == "libx264"
    with pytest.raises(RuntimeError, match="NVENC unavailable"):
        select_encoder("h264_nvenc", *args)
    with pytest.raises(ValueError, match="Encoder"):
        select_encoder("invalid", *args)
    select_encoder.cache_clear()


@pytest.mark.parametrize(
    "settings",
    [
        {"opacity": 0.4},
        {"brightness": 0.2},
        {"contrast": 1.4},
        {"saturation": 0.2},
        {"hue": 120},
        {"brightness": -0.1, "contrast": 1.3, "saturation": 0.5,
         "hue": -67, "opacity": 0.6},
    ],
)
def test_cuda_color_adjustments_match_cpu_without_blas(cuda, settings):
    rng = np.random.default_rng(42)
    layer = rng.random((8, 12, 4), dtype=np.float32)
    layer[..., :3] *= layer[..., 3:4]
    placement = Placement("red", **settings)
    expected = Engine._adjust_layer(layer, placement, CPUBackend())
    actual = Engine._adjust_layer(cuda.upload(layer), placement, cuda)
    np.testing.assert_allclose(cuda.cp.asnumpy(actual), expected, atol=2e-6)


def test_hue_rotation_and_transparent_pixels():
    layer = np.array([[[1, 0, 0, 1], [0, 0, 0, 0]]], dtype=np.float32)
    actual = Engine._adjust_layer(layer, Placement("red", hue=120), CPUBackend())
    np.testing.assert_allclose(actual[0, 0], [0, 1, 0, 1], atol=1e-6)
    np.testing.assert_array_equal(actual[0, 1], [0, 0, 0, 0])


@pytest.mark.parametrize("strength", [-1, 0, 0.5, 1])
def test_cuda_warp_and_composite_match_reference(cuda, strength):
    rng = np.random.default_rng(1128)
    layer = rng.random((32, 48, 4), dtype=np.float32)
    layer[..., :3] *= layer[..., 3:4]
    field = rng.uniform(-3, 3, (32, 48, 2)).astype(np.float32)
    gpu = cuda.warp(cuda.upload(layer), CUDAField(cuda, cuda.upload(field)), strength)
    expected = warp(layer, field, strength)
    np.testing.assert_allclose(cuda.cp.asnumpy(gpu), expected, atol=2e-7)
    background = rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)
    np.testing.assert_allclose(
        cuda.composite(background, [gpu, cuda.upload(layer)]),
        composite(background, [expected, layer]),
        atol=1,
    )


@pytest.mark.parametrize("size", [(48, 32), (24, 16), (73, 49)])
def test_cuda_fields_preserve_coverage_and_overlap_order(cuda, size):
    vectors = np.array(
        [(-1, 16, 16, 8, 8, -5, 3, 4), (-1, 16, 16, 16, 8, 0, 0, 4)], dtype=VECTOR_DTYPE
    )
    width, height = size
    scale = width / 48, height / 32
    actual = cuda.motion_field(vectors, (48, 32), size)
    np.testing.assert_array_equal(
        cuda.cp.asnumpy(actual.data), vector_field(vectors, width, height, scale)
    )
    rng = np.random.default_rng(9)
    flow = rng.uniform(-2, 2, (16, 24, 2)).astype(np.float32)
    valid = np.ones((16, 24), bool)
    valid[3:8, 5:9] = False
    for blend in (0, 0.25):
        actual = cuda.motion_field(vectors, (48, 32), size, flow, valid, blend)
        resized = cv2.resize(flow, size, interpolation=cv2.INTER_LINEAR)
        resized[..., 0] *= width / 24
        resized[..., 1] *= height / 16
        accepted = (
            cv2.resize(valid.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
            >= 1 - 1e-6
        )
        expected = merge_fields(
            vector_field(vectors, width, height, scale, missing=np.nan),
            resized,
            accepted,
            blend,
        )
        np.testing.assert_allclose(cuda.cp.asnumpy(actual.data), expected, atol=1e-5)


def test_cuda_nearest_pull_matches_cpu(cuda):
    rng = np.random.default_rng(34)
    field = rng.integers(-12, 13, (31, 49, 2)).astype(np.float32) / 4
    layer = rng.random((31, 49, 4), dtype=np.float32)
    device_field = CUDAField(cuda, cuda.upload(field))
    for strength in (-1, 0.5, 1):
        actual = cuda.warp(cuda.upload(layer), device_field, strength, nearest=True)
        expected = warp(layer, field, strength, nearest=True)
        np.testing.assert_array_equal(cuda.cp.asnumpy(actual), expected)


def test_cuda_material_retains_colors_after_compression_and_reversal(cuda, tmp_path):
    path = tmp_path / "stripes.png"
    rgba = np.full((32, 32, 4), [255, 0, 0, 255], np.uint8)
    rgba[:, 8:16] = [0, 255, 0, 255]
    rgba[:, 16:24] = [0, 0, 255, 255]
    Image.fromarray(rgba).save(path)
    placement = Placement("stripes", x=48, y=32, recovery=0.15)
    material = Material(path, placement, (96, 64), backend=cuda)
    reference = Material(path, placement, (96, 64))
    initial = cuda.cp.asnumpy(material.render())
    for scale in (0.125, 8):
        field = np.zeros((64, 96, 2), np.float32)
        field[..., 0] = (np.arange(96) - 48) * (1 / scale - 1)
        uploaded = CUDAField(cuda, cuda.upload(field))
        np.testing.assert_allclose(
            advance_points(reference.points, field, 1),
            uploaded.advance_points(reference.points, 1),
            atol=1e-4,
        )
        material.advance(uploaded)
        reference.advance(field)
        np.testing.assert_array_equal(
            cuda.cp.asnumpy(material.render()), reference.render()
        )
    np.testing.assert_array_equal(cuda.cp.asnumpy(material.render()), initial)


@pytest.mark.parametrize(
    "transport,coverage",
    [
        ("warp", "particles"),
        ("material", "particles"),
        ("pixels", "particles"),
        ("paint", "particles"),
        ("paint", "motion"),
    ],
)
@pytest.mark.parametrize("media", [(192, 128)], indirect=True)
def test_cuda_engine_seeking_preview_and_nvenc_vfr_export(
    cuda, media, tmp_path, transport, coverage
):
    video, asset = media
    project = Project(
        str(video),
        {"red": str(asset)},
        (
            Placement(
                "red",
                x=32,
                y=32,
                transport=transport,
                paint_recovery=0.65,
                paint_coverage=coverage,
            ),
        ),
    )
    cache = tmp_path / "cache"
    with Engine(video, cache_dir=cache, backend="cpu", playback=True) as cpu:
        expected = cpu.render(project, 5)
        preview = cpu.playback_frame(project, 5)
    with Engine(video, cache_dir=cache, backend="cuda", playback=True) as gpu:
        actual = gpu.render(project, 5)
        np.testing.assert_allclose(actual, expected, atol=1)
        gpu.render(project, 0)
        np.testing.assert_array_equal(gpu.render(project, 5), actual)
        assert gpu.playback_frame(project, 5) == preview
        static = replace(
            project, placements=(replace(project.placements[0], strength=0),)
        )
        assert gpu.render(static, 5)[30, 25].tolist() == [255, 0, 0]
        # Vary frame intervals to exercise hardware packet timestamps and durations.
        gpu.time_base = Fraction(1, 24000)
        gpu.timestamps = [Fraction(i * i + 1000 * i, 24000) for i in range(gpu.count)]
        gpu.frame_durations = [
            b - a for a, b in zip(gpu.timestamps, gpu.timestamps[1:])
        ] + [Fraction(1, 24)]
        try:
            select_encoder("h264_nvenc", gpu.width, gpu.height, gpu.fps, gpu.time_base)
        except RuntimeError as error:
            if os.environ.get("QUANTAFRAME_REQUIRE_CUDA") == "1":
                raise
            pytest.skip(str(error))
        path = tmp_path / "nvenc.mp4"
        gpu.export(project, path, encoder="h264_nvenc")
        with av.open(str(path)) as source:
            decoded = list(source.decode(video=0))
        assert len(decoded) == gpu.count
        assert [f.time for f in decoded] == pytest.approx(
            [float(t) for t in gpu.timestamps], abs=1e-5
        )
        assert (
            np.abs(decoded[5].to_ndarray(format="rgb24").astype(float) - actual).mean()
            < 15
        )


@pytest.mark.parametrize("direction", [(1, 0), (-1, 0), (0, -1)])
def test_cuda_pixel_collisions_match_source_order_and_reversal(
    cuda, tmp_path, direction
):
    path = tmp_path / "pixels.png"
    rng = np.random.default_rng(7)
    rgba = rng.integers(0, 256, (48, 48, 4), dtype=np.uint8)
    Image.fromarray(rgba).save(path)
    placement = Placement("pixels", x=48, y=32, transport="pixels")
    cpu = PixelMemory(path, placement, (96, 64))
    gpu = PixelMemory(path, placement, (96, 64), backend=cuda)
    # Force many simultaneous collisions, including identical directional ranks.
    cpu.points[:] = np.floor(cpu.points / 8) * 8
    gpu.points[:] = cpu.points
    cpu.direction = gpu.direction = np.array(direction, np.float32)
    np.testing.assert_array_equal(cuda.cp.asnumpy(gpu.render()), cpu.render())
    cpu.points[:] = cpu.start
    gpu.points[:] = gpu.start
    np.testing.assert_array_equal(cuda.cp.asnumpy(gpu.render()), cpu.render())


def test_cuda_adjusted_layer_render_playback_and_export(cuda, media, tmp_path):
    video, asset = media
    placement = Placement(
        "red", x=32, y=32, strength=0, brightness=0.1, contrast=1.2,
        saturation=0.6, hue=75, opacity=0.5,
    )
    project = Project(str(video), {"red": str(asset)}, (placement,))
    with Engine(video, backend="cpu", playback=True) as cpu:
        expected = cpu.render(project, 3)
    with Engine(video, backend="cuda", playback=True) as gpu:
        actual = gpu.render(project, 3)
        np.testing.assert_allclose(actual, expected, atol=1)
        with Image.open(BytesIO(gpu.playback_frame(project, 3))) as preview:
            assert preview.size == (gpu.width, gpu.height)
        output = tmp_path / "adjusted.mp4"
        gpu.export(project, output, encoder="libx264")
        with av.open(str(output)) as source:
            frames = list(source.decode(video=0))
        assert len(frames) == gpu.count
        assert np.abs(frames[3].to_ndarray(format="rgb24").astype(float) - expected).mean() < 15
