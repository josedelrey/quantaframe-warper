"""Fast lossless RGB backgrounds and small optical-flow inputs."""

import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def flow_size(width, height):
    scale = min(1, 960 / max(width, height))
    return max(16, round(width * scale)), max(16, round(height * scale))


def _grayscale(rgb):
    gray = np.asarray(Image.fromarray(rgb).convert("L"))
    size = flow_size(rgb.shape[1], rgb.shape[0])
    if gray.shape[::-1] != size:
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return gray


def _save_derived(path, write):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            write(output)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_gray(root, index, rgb):
    gray = _grayscale(rgb)
    np.save(root / f"gray-{index}.npy", gray, allow_pickle=False)


def read_gray(root, index, width, height):
    path = root / f"gray-{index}.npy"
    try:
        return np.load(path, allow_pickle=False)
    except (FileNotFoundError, ValueError, EOFError):
        gray = _grayscale(read_background(root, index, width, height))
        try:
            _save_derived(path, lambda out: np.save(out, gray, allow_pickle=False))
        except OSError:
            # The derived cache is optional when reopening older sessions.
            pass
        return gray


def read_background(root, index, width, height):
    path = root / f"{index}.rgb"
    if path.exists() and path.stat().st_size == width * height * 3:
        return np.fromfile(path, dtype=np.uint8).reshape(height, width, 3)
    # Existing PNG caches remain usable without reanalyzing the video. Upgrade
    # each background lazily so later renders avoid PNG decompression as well.
    with Image.open(root / f"{index}.png") as image:
        rgb = np.array(image)
    try:
        _save_derived(path, rgb.tofile)
    except OSError:
        pass
    return rgb
