import numpy as np
from PIL import Image

from quantaframe_warper import Engine, Placement, Project
from quantaframe_warper.pixels import PixelMemory


def test_overlap_order_reverses_and_hidden_pixels_reappear(tmp_path):
    path = tmp_path / "pair.png"
    colors = [[255, 0, 0, 255], [0, 0, 255, 255]]
    Image.fromarray(np.array([colors], dtype=np.uint8)).save(path)
    placement = Placement("pair", x=11, y=9.5, transport="pixels", recovery=1)
    pixels = PixelMemory(path, placement, (32, 24))
    initial = pixels.render()
    np.testing.assert_array_equal(initial[9, 10:12], np.array(colors) / 255)

    def advance(pull_x):
        field = np.zeros((24, 32, 2), np.float32)
        field[..., 0] = pull_x
        pixels.advance(field)

    x = np.arange(32)
    advance((x - 14) * 3)
    np.testing.assert_array_equal(pixels.points[:, 0], [13, 13.25])
    compressed = pixels.render()
    assert np.count_nonzero(compressed[..., 3]) == 1
    np.testing.assert_array_equal(compressed[9, 13], [0, 0, 1, 1])

    advance(1)
    reversed_pixels = pixels.render()
    assert np.count_nonzero(reversed_pixels[..., 3]) == 1
    np.testing.assert_array_equal(reversed_pixels[9, 12], [1, 0, 0, 1])

    advance(13 + (x - 14) / 4 - x)
    np.testing.assert_array_equal(pixels.points, pixels.start)
    np.testing.assert_array_equal(pixels.render()[9, 10:12], initial[9, 10:12])


def test_pixel_upscaling_keeps_source_colors_and_transparency(tmp_path):
    path = tmp_path / "pixels.png"
    Image.fromarray(
        np.array([[[255, 0, 0, 128], [0, 255, 0, 0], [0, 0, 255, 255]]], np.uint8)
    ).save(path)
    placement = Placement("pixels", x=8, y=5, scale=2, rotation=90, transport="pixels")
    layer = PixelMemory(path, placement, (16, 12)).render()
    assert np.count_nonzero(layer[..., 3]) == 8
    np.testing.assert_allclose(layer[2, 9], [128 / 255, 0, 0, 128 / 255])
    np.testing.assert_array_equal(layer[3:5, 9:11], np.zeros((2, 2, 4)))
    np.testing.assert_array_equal(layer[6, 9], [0, 0, 1, 1])


def test_point_advancement_handles_more_than_one_opencv_batch(tmp_path):
    path = tmp_path / "large.png"
    Image.new("RGBA", (192, 192), "red").save(path)
    placement = Placement("large", x=98, y=98, transport="pixels")
    pixels = PixelMemory(path, placement, (200, 200))
    field = np.zeros((200, 200, 2), np.float32)
    field[..., 0] = -1
    pixels.advance(field, strength=2)
    np.testing.assert_array_equal(pixels.points, pixels.start + [2, 0])


def test_pixel_replay_closes_block_boundary_gaps_with_source_colors(media, tmp_path):
    video, _ = media
    path = tmp_path / "split.png"
    colors = np.array([[255, 0, 0, 255], [0, 0, 255, 255]], np.uint8)
    source = np.tile(np.repeat(colors, 24, axis=0)[None], (24, 1, 1))
    Image.fromarray(source).save(path)
    placement = Placement("split", x=48, y=32, scale=0.5, transport="pixels")
    project = Project(str(video), {"split": str(path)}, (placement,))
    background_project = Project(str(video))
    size = (96, 64)
    field = np.zeros((size[1], size[0], 2), np.float32)
    field[:, :48, 0] = 2
    field[:, 48:, 0] = -2
    seam = np.s_[29:35, 47]

    with Engine(video, optical_flow=False) as session:
        session._motion_field = lambda *args, **kwargs: field
        background = session.render(background_project, 1)
        rendered = session.render(project, 1)
    changed = np.any(rendered != background, axis=-1)
    assert changed[seam].all()
    assert set(map(tuple, rendered[changed])) == {(255, 0, 0), (0, 0, 255)}
