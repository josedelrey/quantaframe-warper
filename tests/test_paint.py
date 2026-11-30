from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from quantaframe_warper import Placement, Project
from quantaframe_warper.paint import ViscousPaint


def test_isolated_paint_particle_occupies_one_output_pixel(tmp_path):
    path = tmp_path / "pixel.png"
    Image.new("RGBA", (1, 1), "red").save(path)
    placement = Placement("paint", x=8.5, y=8.5, scale=2, transport="paint")
    paint = ViscousPaint(path, placement, (16, 16))
    paint.initial = None
    layer = paint.render()
    y, x = np.nonzero(layer[..., 3])
    assert len(x) == 1
    np.testing.assert_array_equal(layer[y, x], np.tile([1, 0, 0, 1], (len(x), 1)))


def test_large_paint_retains_every_nontransparent_pixel(tmp_path):
    path = tmp_path / "large.png"
    Image.new("RGBA", (256, 200), "red").save(path)
    paint = ViscousPaint(
        path, Placement("paint", x=130, y=110, transport="paint"), (300, 240)
    )
    assert len(paint.points) == 256 * 200


def test_particle_layers_stay_hidden_until_they_separate(tmp_path):
    path = tmp_path / "stripe.png"
    rgba = np.zeros((4, 8, 4), np.uint8)
    rgba[:] = [255, 0, 0, 255]
    Image.fromarray(rgba).save(path)
    base = Placement(
        "paint", x=20, y=16, transport="paint", viscosity=0, cohesion=0, inertia=0
    )
    single = ViscousPaint(path, base, (48, 32))
    multiple = ViscousPaint(path, replace(base, paint_layers=4), (48, 32))
    np.testing.assert_array_equal(multiple.render(), single.render())
    # A uniform translation leaves copies within their parent pixel.
    field = np.zeros((32, 48, 2), np.float32)
    field[..., 0] = -2
    single.advance(field)
    multiple.advance(field)
    np.testing.assert_array_equal(multiple.render(), single.render())
    # Expansion spreads the subpixel copies into additional output pixels.
    field[..., 0] = (np.arange(48) - 22) * -0.5
    single.advance(field)
    multiple.advance(field)
    assert np.count_nonzero(multiple.render()[..., 3]) > np.count_nonzero(
        single.render()[..., 3]
    )
    assert set(map(tuple, np.unique(multiple.render().reshape(-1, 4), axis=0))) <= {
        (0, 0, 0, 0),
        (1, 0, 0, 1),
    }


@pytest.mark.parametrize("count", [0, 9, 1.5, True])
def test_invalid_paint_layer_count(count):
    with pytest.raises(ValueError, match="paint_layers"):
        Placement("paint", paint_layers=count)


def test_motion_fill_covers_expansion_and_preserves_particles(tmp_path):
    path = tmp_path / "stripes.png"
    colors = np.array([[255, 0, 0, 255], [0, 0, 255, 255]], np.uint8)
    Image.fromarray(np.tile(colors, (4, 4, 1))).save(path)
    base = Placement(
        "paint", x=20, y=16, transport="paint", viscosity=0, cohesion=0, inertia=0
    )
    particles = ViscousPaint(path, base, (48, 32))
    filled = ViscousPaint(path, replace(base, paint_coverage="motion"), (48, 32))
    field = np.zeros((32, 48, 2), np.float32)
    field[..., 0] = (np.arange(48) - 20) * -0.5
    particles.advance(field)
    filled.advance(field)
    np.testing.assert_array_equal(filled.points, particles.points)
    sparse, covered = particles.render(), filled.render()
    assert np.count_nonzero(covered[..., 3]) > np.count_nonzero(sparse[..., 3])
    mask = sparse[..., 3] > 0
    np.testing.assert_array_equal(covered[mask], sparse[mask])
    assert set(map(tuple, np.unique(covered.reshape(-1, 4), axis=0))) <= {
        (0, 0, 0, 0),
        (1, 0, 0, 1),
        (0, 0, 1, 1),
    }
    field[..., 0] = np.arange(48) - 20
    particles.advance(field)
    filled.advance(field)
    np.testing.assert_array_equal(filled.points, particles.points)


def test_paint_recovers_pigments_when_compression_reverses(tmp_path):
    path = tmp_path / "paint.png"
    palette = np.array([[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]], np.uint8)
    Image.fromarray(np.tile(np.repeat(palette, 8, axis=0), (8, 1, 1))).save(path)
    placement = Placement(
        "paint", x=48, y=32, transport="paint", viscosity=0, cohesion=0, inertia=0
    )
    paint = ViscousPaint(path, placement, (96, 64))
    initial = paint.points.copy()
    field = np.zeros((64, 96, 2), np.float32)
    x = np.arange(96) - 48
    field[..., 0] = x * 7
    paint.advance(field)
    assert np.ptp(paint.points[:, 0]) < np.ptp(initial[:, 0]) / 4
    field[..., 0] = x * -0.875
    paint.advance(field)
    np.testing.assert_allclose(paint.points, initial, atol=0.3)
    rgba = np.unique(paint.render().reshape(-1, 4), axis=0)
    np.testing.assert_array_equal(
        rgba, np.unique(np.vstack((palette / 255, np.zeros(4))), axis=0)
    )


def test_paint_controls_change_transport(tmp_path):
    path = tmp_path / "pair.png"
    Image.new("RGBA", (2, 1), "red").save(path)
    base = Placement(
        "paint", x=32, y=16, transport="paint", viscosity=0, cohesion=0, inertia=0
    )
    field = np.zeros((32, 64, 2), np.float32)

    def placed(**options):
        paint = ViscousPaint(path, replace(base, **options), (64, 32))
        paint.points[:] = [[30, 16], [33, 16]]
        return paint

    free = placed()
    sticky = placed(cohesion=1)
    free.advance(field)
    sticky.advance(field)
    assert np.ptp(sticky.points[:, 0]) < np.ptp(free.points[:, 0])

    field[:, :32, 1] = -2
    viscous = placed(viscosity=1)
    free.advance(field)
    viscous.advance(field)
    assert np.ptp(viscous.velocity[:, 1]) < np.ptp(free.velocity[:, 1])

    heavy = placed(inertia=1)
    heavy.advance(field)
    heavy.advance(np.zeros_like(field))
    assert heavy.velocity[0, 1] > 0
    free.advance(np.zeros_like(field))
    assert free.velocity[0, 1] == 0


def test_paint_settings_round_trip_and_reject_invalid_values():
    placement = Placement(
        "paint", transport="paint", viscosity=0.2, cohesion=0.4, inertia=0.8
    )
    project = Project("video.mp4", {"paint": "paint.png"}, (placement,))
    assert Project.from_dict(project.to_dict()) == project
    for name in ("viscosity", "cohesion", "inertia", "paint_recovery"):
        with pytest.raises(ValueError, match=name):
            replace(placement, **{name: 1.5})
    assert (
        Project.from_dict(
            Project(
                "video.mp4",
                {"paint": "paint.png"},
                (replace(placement, paint_coverage="motion"),),
            ).to_dict()
        )
        .placements[0]
        .paint_coverage
        == "motion"
    )
    with pytest.raises(ValueError, match="paint_coverage"):
        replace(placement, paint_coverage="unknown")


def test_paint_recovery_restores_shape_without_anchoring_it(tmp_path):
    path = tmp_path / "stripe.png"
    Image.new("RGBA", (9, 3), "red").save(path)
    base = Placement(
        "paint", x=32, y=16, transport="paint", viscosity=0, cohesion=0, inertia=0
    )
    field = np.zeros((32, 64, 2), np.float32)
    field[..., 0] = -2
    free = ViscousPaint(path, base, (64, 32))
    recovery = ViscousPaint(path, replace(base, paint_recovery=1), (64, 32))
    original_width = np.ptp(recovery.points[:, 0])
    recovery.advance(field)
    np.testing.assert_allclose(recovery.points, free.points + [2, 0], atol=1e-5)
    free.advance(field)
    for paint in (free, recovery):
        center_x = paint.points[:, 0].mean()
        paint.points[:, 0] = center_x + (paint.points[:, 0] - center_x) * 0.25
    field.fill(0)
    for _ in range(8):
        free.advance(field)
        recovery.advance(field)
    assert np.ptp(recovery.points[:, 0]) > np.ptp(free.points[:, 0]) + 1
    assert np.ptp(recovery.points[:, 0]) < original_width
    np.testing.assert_allclose(
        recovery.points.mean(axis=0), free.points.mean(axis=0), atol=1e-5
    )
