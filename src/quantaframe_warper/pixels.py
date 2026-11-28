"""Transport independent source pixels while retaining hidden colors."""

import numpy as np

from .backend import CPUBackend
from .material import advance_points
from .motion import load_texture, place_points, place_texture


class PixelMemory:
    def __init__(self, path, placement, size, pixel_scale=(1, 1), backend=None):
        self._backend = backend if backend is not None else CPUBackend()
        texture = load_texture(path)
        self.pull_layer = self._backend.upload(
            place_texture(texture, placement, size, pixel_scale, nearest=True)
        )
        height, width = texture.shape[:2]
        y, x = np.nonzero(texture[..., 3])
        self.colors = texture[y, x]
        source = np.stack((x, y), axis=-1)
        self.start = place_points(source, placement, (width, height), pixel_scale)
        self.points = self.start.copy()
        self.direction = np.array([1, 0], dtype=np.float32)
        self.size = size

    def advance(self, field, strength=1):
        if strength == 0 or not self.points.size:
            return
        points = advance_points(self.points, field, strength)
        movement = (points - self.points).mean(axis=0)
        distance = np.linalg.norm(movement)
        if distance > 0.01:
            self.direction = movement / distance
        # Pull coverage can reuse a source color without creating another point.
        self.pull_layer = self._backend.warp(
            self.pull_layer, field, strength, nearest=True
        )
        self.points = points

    def render(self):
        if self._backend.is_cuda:
            return self._backend.pixels(self)
        width, height = self.size
        layer = self.pull_layer.copy()
        x, y = np.floor(self.points + 0.5).T
        visible = np.flatnonzero((x >= 0) & (x < width) & (y >= 0) & (y < height))
        if not visible.size:
            return layer

        vx, vy = x[visible].astype(np.intp), y[visible].astype(np.intp)
        left, top = vx.min(), vy.min()
        region_width, region_height = vx.max() - left + 1, vy.max() - top + 1
        destination = (vy - top) * region_width + vx - left
        # As with material folds, the leading side of the original placement wins.
        # A source pixel later in scan order wins a tie.
        priority = self.start[visible] @ self.direction
        best = np.full(region_width * region_height, -np.inf, dtype=np.float32)
        np.maximum.at(best, destination, priority)
        leading = priority == best[destination]
        owners = np.full(region_width * region_height, -1, dtype=np.intp)
        np.maximum.at(owners, destination[leading], visible[leading])
        occupied = np.flatnonzero(owners >= 0)
        positions = (
            (occupied // region_width + top) * width + occupied % region_width + left
        )
        layer.reshape(-1, 4)[positions] = self.colors[owners[occupied]]
        return layer
