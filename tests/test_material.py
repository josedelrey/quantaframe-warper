from dataclasses import replace
from io import BytesIO

import av
import numpy as np
import pytest
from PIL import Image

from quantaframe_warper import Engine, Placement, Project
from quantaframe_warper import engine as engine_module
from quantaframe_warper.material import Material


def compression_field(size, scale, center):
    width, height = size
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    field = np.zeros((height, width, 2), np.float32)
    field[..., 0] = (x - center) * (1 / scale - 1)
    return field


@pytest.mark.parametrize("recovery,steps", [(0, 1), (0.15, 25), (1, 25)])
def test_compressed_material_recovers_hidden_colors(tmp_path, recovery, steps):
    path = tmp_path / "stripes.png"
    colors = np.array(
        [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 0, 255]],
        np.uint8,
    )
    rgba = np.tile(np.repeat(colors, 4, axis=0)[None], (16, 1, 1))
    Image.fromarray(rgba).save(path)
    material = Material(
        path, Placement("stripes", x=48, y=32, recovery=recovery), (96, 64)
    )
    initial_points = material.points.copy()
    initial = material.render()
    scale = 0.125 if steps == 1 else 0.9
    for _ in range(steps):
        material.advance(compression_field((96, 64), scale, 48))
    collapsed = material.render()
    assert np.count_nonzero(collapsed[..., 3]) < np.count_nonzero(initial[..., 3]) / 4
    # The narrow raster cannot contain every original stripe, but none are lost
    # from the material. Inverse motion exposes the same texture again.
    for _ in range(steps):
        material.advance(compression_field((96, 64), 1 / scale, 48))
    np.testing.assert_allclose(material.points, initial_points, atol=0.3)
    np.testing.assert_array_equal(material.render(), initial)
    np.testing.assert_array_equal(material.texture * 255, rgba)


def test_recovery_separates_collapsed_neighbors_without_color_blending(tmp_path):
    path = tmp_path / "checker.png"
    rgba = np.zeros((32, 32, 4), np.uint8)
    rgba[::2] = [255, 0, 0, 255]
    rgba[1::2] = [0, 0, 255, 255]
    Image.fromarray(rgba).save(path)
    material = Material(path, Placement("checker", x=48, y=32, recovery=0.5), (96, 64))
    material.points[..., 0] = 48
    field = np.zeros((64, 96, 2), np.float32)
    material.advance(field)
    assert np.isfinite(material.points).all()
    assert np.ptp(material.points[..., 0]) > 0
    rendered = material.render()
    palette = set(map(tuple, rendered.reshape(-1, 4)))
    assert palette <= {(0, 0, 0, 0), (1, 0, 0, 1), (0, 0, 1, 1)}


@pytest.mark.parametrize("transport", ["material", "pixels"])
def test_memory_replay_preview_export_and_static_strength(
    media, tmp_path, monkeypatch, transport
):
    video, asset = media
    placement = Placement("red", x=32, y=32, duration=8, transport=transport)
    project = Project(str(video), {"red": str(asset)}, (placement,))
    monkeypatch.setattr(engine_module, "_PLAYBACK_MAX_EDGE", 48)
    with Engine(video, playback=True) as session:
        later = session.render(project, 5)
        assert later[30, 40, 0] > 245 and later[30, 40, 1] < 10
        session.render(project, 0)
        np.testing.assert_array_equal(session.render(project, 5), later)
        with monkeypatch.context() as patch:

            def unexpected_flow(*args):
                pytest.fail("Playback requested optical flow")

            patch.setattr(session._flow, "motion_field", unexpected_flow)
            preview = session.playback_frame(project, 5)
            session.playback_frame(project, 0)
            assert session.playback_frame(project, 5) == preview
        with Image.open(BytesIO(preview)) as image:
            assert image.size == (48, 32)
        static = replace(project, placements=(replace(placement, strength=0),))
        np.testing.assert_array_equal(
            session.render(static, 0)[24:40, 24:40],
            session.render(static, 5)[24:40, 24:40],
        )
        output = tmp_path / "material.mp4"
        session.export(project, output)
        with av.open(str(output)) as source:
            frames = list(source.decode(video=0))
        assert len(frames) == session.count
        assert frames[5].time == pytest.approx(5 / 24)
        assert (
            np.abs(frames[5].to_ndarray(format="rgb24").astype(float) - later).mean()
            < 15
        )
        with av.open(str(video)) as source:
            background = list(source.decode(video=0))[8].to_ndarray(format="rgb24")
        np.testing.assert_array_equal(session.render(project, 8), background)


def test_material_settings_validation():
    with pytest.raises(ValueError, match="transport"):
        Placement("red", transport="unknown")
    with pytest.raises(ValueError, match="recovery"):
        Placement("red", recovery=-1)
    with pytest.raises(ValueError, match="recovery"):
        Placement("red", recovery=float("nan"))


def test_fold_keeps_both_sides_and_reverses_visibility(tmp_path):
    path = tmp_path / "fold.png"
    rgba = np.full((16, 32, 4), [255, 0, 0, 255], np.uint8)
    rgba[:, 16:] = [0, 0, 255, 255]
    Image.fromarray(rgba).save(path)
    material = Material(path, Placement("fold", x=48, y=32), (96, 64))
    material.points[..., 0] = [40, 48, 40]
    material.direction = np.array([1, 0], np.float32)
    np.testing.assert_array_equal(material.render()[30, 44], [0, 0, 1, 1])
    material.direction *= -1
    np.testing.assert_array_equal(material.render()[30, 44], [1, 0, 0, 1])


def test_recovery_reduces_local_distortion_without_resisting_affine_motion(tmp_path):
    path = tmp_path / "grid.png"
    Image.new("RGBA", (64, 64), "red").save(path)
    material = Material(path, Placement("grid", x=48, y=48, recovery=1), (96, 96))
    material.points[2, 2, 0] += 6
    before = np.linalg.norm(material.points - material.rest)
    material.advance(np.zeros((96, 96, 2), np.float32))
    assert np.linalg.norm(material.points - material.rest) < before
