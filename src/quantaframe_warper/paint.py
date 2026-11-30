"""Video-driven paint with persistent pigment and temporary neighborhoods."""

import cv2
import numpy as np

from .backend import CPUBackend
from .material import advance_points
from .motion import load_texture, place_points, place_texture


class ViscousPaint:
    def __init__(self, path, placement, size, pixel_scale=(1, 1), backend=None):
        self.backend = backend if backend is not None else CPUBackend()
        self.size = size
        texture = load_texture(path)
        self.initial = self.backend.upload(
            place_texture(texture, placement, size, pixel_scale, nearest=True)
        )
        self.coverage = self.initial if placement.paint_coverage == "motion" else None
        height, width = texture.shape[:2]
        y, x = np.nonzero(texture[..., 3])
        self.colors = texture[y, x]
        self.points = place_points(
            np.stack((x, y), axis=-1), placement, (width, height), pixel_scale
        )
        self.original_count = len(self.points)
        self.layers = placement.paint_layers
        if self.layers > 1 and self.original_count:
            # Distribute copies within the original texel, in source coordinates.
            # They share color but independently sample motion and interact.
            copies = []
            for index in range(1, self.layers):
                offset = np.array(
                    [
                        ((index * 0.61803398875) % 1 - 0.5) * 0.9,
                        ((index * 0.41421356237) % 1 - 0.5) * 0.9,
                    ]
                )
                copies.append(
                    place_points(
                        np.stack((x, y), axis=-1) + offset,
                        placement,
                        (width, height),
                        pixel_scale,
                    )
                )
            self.points = np.concatenate([self.points, *copies])
            self.colors = np.tile(self.colors, (self.layers, 1))
        self.velocity = np.zeros_like(self.points)
        self.copy_offsets = None
        if self.layers > 1 and self.original_count:
            parents = (
                np.arange(len(self.points) - self.original_count) % self.original_count
            )
            self.copy_offsets = (
                self.points[self.original_count :] - self.points[parents]
            )
        self.viscosity = placement.viscosity
        self.cohesion = placement.cohesion
        self.inertia = placement.inertia * 0.85
        self.recovery = placement.paint_recovery
        self.rest = self.points.copy() if self.recovery else None
        self.spacing = max(1.0, placement.scale * max(pixel_scale))
        self.cell_size = max(2.0, 2.0 * self.spacing, max(size) / 240)
        self.columns = max(1, int(np.ceil(size[0] / self.cell_size)))
        self.rows = max(1, int(np.ceil(size[1] / self.cell_size)))

    def advance(self, field, strength=1):
        if strength == 0 or not self.points.size:
            return
        guided = advance_points(self.points, field, strength) - self.points
        if self.coverage is not None:
            self.coverage = self.backend.warp(
                self.coverage, field, strength, nearest=True
            )
        velocity = self.velocity * self.inertia + guided * (1 - self.inertia)
        x, y = self.points.T
        width, height = self.size
        active = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        velocity[~active] = 0
        if np.any(active):
            if self.viscosity or self.cohesion:
                velocity[active] = self._interact(self.points[active], velocity[active])
            if self.rest is not None:
                velocity[active] += self._recover_shape(
                    active, velocity[active], guided[active]
                )
        self.velocity = velocity
        if np.any(velocity):
            self.points += velocity
            self.initial = None
        elif self.coverage is not None:
            self.initial = None

    def _recover_shape(self, active, velocity, guided):
        predicted = self.points[active] + velocity
        center = predicted.mean(axis=0)
        relative = predicted - center
        rest = self.rest[active]
        rest -= rest.mean(axis=0)
        # Match the current center and rotation so recovery can travel with
        # the video. There are no spring links between pigment particles.
        cosine = np.sum(rest * relative)
        sine = np.sum(rest[:, 0] * relative[:, 1] - rest[:, 1] * relative[:, 0])
        angle = np.arctan2(sine, cosine)
        a, b = np.cos(angle), np.sin(angle)
        target = rest @ np.array([[a, b], [-b, a]], np.float32)
        correction = target - relative
        distance = np.linalg.norm(correction, axis=1, keepdims=True)
        # Give changes in the video field priority over shape recovery.
        deformation = (guided - guided.mean(axis=0)) / self.spacing
        influence = 1 / (1 + np.sum(deformation**2, axis=1, keepdims=True))
        gain = np.minimum(0.1, self.spacing * 0.25 / np.maximum(distance, 1e-6))
        correction[distance[:, 0] < 1e-4] = 0
        return correction * (gain * influence * self.recovery)

    def _interact(self, points, velocity):
        x, y = points.T / self.cell_size
        cells = y.astype(np.intp) * self.columns + x.astype(np.intp)

        def gather(weights=None):
            values = np.bincount(cells, weights, minlength=self.rows * self.columns)
            counts = values.reshape(self.rows, self.columns).astype(np.float32)
            return cv2.GaussianBlur(counts, (5, 5), 0, borderType=cv2.BORDER_CONSTANT)

        density = gather()

        # Bilinear reads avoid changing the interaction abruptly at cell edges.
        # OpenCV's coordinate map is limited to a signed short in either axis.
        def sample(grid):
            return np.concatenate(
                [
                    cv2.remap(
                        grid,
                        x[i : i + 16000, None] - 0.5,
                        y[i : i + 16000, None] - 0.5,
                        cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )[:, 0]
                    for i in range(0, len(x), 16000)
                ]
            )

        mass = sample(density)
        if self.viscosity:
            pooled = (
                np.stack([sample(gather(v)) for v in velocity.T], axis=-1)
                / mass[:, None]
            )
            velocity += (pooled - velocity) * self.viscosity
        if self.cohesion:
            center = (
                np.stack([sample(gather(p)) for p in points.T], axis=-1) / mass[:, None]
            )
            # Pull loose edges in gently. Crowded particles can overlap without
            # pressure or permanent bonds, and density limits further attraction.
            normal_density = (self.cell_size / self.spacing) ** 2 * self.layers
            loose = np.clip(1 - mass / normal_density, 0, 1)
            shift = np.clip(center - points, -self.spacing, self.spacing)
            velocity += shift * (0.22 * self.cohesion * loose[:, None])
        return velocity

    def render(self):
        if self.initial is not None:
            return self.initial
        width, height = self.size
        if self.coverage is None:
            layer = np.zeros((height, width, 4), dtype=np.float32)
        elif self.backend.is_cuda:
            layer = self.backend.cp.asnumpy(self.coverage)
        else:
            layer = self.coverage.copy()
        x, y = np.floor(self.points + 0.5).T
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        if self.layers > 1 and self.original_count:
            parents = np.arange(len(x) - self.original_count) % self.original_count
            relative = self.points[self.original_count :] - self.points[parents]
            separated = np.any(np.abs(relative - self.copy_offsets) > 1 / 32, axis=1)
            inside[self.original_count :] &= (
                (x[self.original_count :] != x[parents])
                | (y[self.original_count :] != y[parents])
            ) & separated
        visible = np.flatnonzero(inside)
        if not visible.size:
            return self.backend.upload(layer)
        x, y = x[visible].astype(np.intp), y[visible].astype(np.intp)
        left, top, right, bottom = x.min(), y.min(), x.max(), y.max()
        # Originals take priority over copies, then source order breaks ties.
        seed_width = right - left + 1
        seed_height = bottom - top + 1
        destinations = (y - top) * seed_width + x - left
        owners = np.full((seed_height, seed_width), -1, np.int32)
        ranks = np.where(
            visible < self.original_count, visible + len(self.points), visible
        )
        np.maximum.at(owners.ravel(), destinations, ranks)
        occupied = owners >= 0
        owners[occupied] %= len(self.points)
        layer[top : bottom + 1, left : right + 1][occupied] = self.colors[
            owners[occupied]
        ]
        return self.backend.upload(layer)
