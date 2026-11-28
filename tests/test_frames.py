import cv2
import numpy as np
import pytest
from PIL import Image

from quantaframe_warper import Engine, Project
from quantaframe_warper.frames import flow_size, read_background


def test_raw_background_and_gray_cache_preserve_decoded_pixels(media):
    video, _ = media
    with Engine(video) as engine:
        frame = engine.render(Project(str(video)), 3)
        expected = np.asarray(Image.fromarray(frame).convert("L"))
        size = flow_size(engine.width, engine.height)
        if expected.shape[::-1] != size:
            expected = cv2.resize(expected, size, interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(engine._flow._gray(3), expected)
        np.testing.assert_array_equal(
            read_background(engine.root, 3, engine.width, engine.height), frame
        )


def test_legacy_png_cache_is_reused_without_analysis(media, tmp_path, monkeypatch):
    video, _ = media
    project = Project(str(video))
    cache = tmp_path / "cache"
    with Engine(video, cache_dir=cache) as first:
        expected = first.render(project, 3)
        root = first.root
        for i in range(first.count):
            rgb = read_background(root, i, first.width, first.height)
            Image.fromarray(rgb).save(root / f"{i}.png")
            (root / f"{i}.rgb").unlink()
            (root / f"gray-{i}.npy").unlink()

    def unexpected_prepare(*args):
        pytest.fail("A legacy cache should not require reanalysis")

    monkeypatch.setattr(Engine, "_prepare", unexpected_prepare)
    with Engine(video, cache_dir=cache) as reopened:
        np.testing.assert_array_equal(reopened.render(project, 3), expected)
        assert (root / "3.rgb").exists()
        assert reopened._flow._gray(3).shape == expected.shape[:2]


def test_export_render_failure_preserves_existing_file(media, tmp_path, monkeypatch):
    video, _ = media
    output = tmp_path / "export.mp4"
    output.write_bytes(b"existing output")
    with Engine(video) as engine:
        original = engine.render

        def fail_render(project, frame):
            if frame == 2:
                raise RuntimeError("Render failed")
            return original(project, frame)

        monkeypatch.setattr(engine, "render", fail_render)
        with pytest.raises(RuntimeError, match="Render failed"):
            engine.export(Project(str(video)), output, encoder="libx264")
    assert output.read_bytes() == b"existing output"
    assert set(tmp_path.glob("*.mp4")) == {video, output}
