"""Persistent sticker texture and a soft mesh driven by inverse pull maps."""

import cv2
import numpy as np

from .motion import load_texture, place_points

_X_STEP = np.array([1, 0], dtype=np.float32)
_Y_STEP = np.array([0, 1], dtype=np.float32)


def _sample(field, points):
    points = points.astype(np.float32, copy=False)
    return cv2.remap(
        field,
        points[..., 0],
        points[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def advance_points(points, field, strength):
    """Solve current + pull(current) = previous for independently moved points.

    Codec fields are destination-to-previous maps. Negating their displacement
    at the old position alone would give the wrong compression and expansion.
    Local Newton steps invert smooth regions. Discontinuous or singular regions
    fall back to a bounded displacement estimate.
    """
    if hasattr(field, "advance_points"):
        return field.advance_points(points, strength)
    pull = field if strength == 1 else field * strength
    if points.ndim == 2:
        # OpenCV remap requires each coordinate-map dimension to fit in a short.
        result = np.empty_like(points)
        batch_size = 16_384
        for start in range(0, len(points), batch_size):
            batch = slice(start, start + batch_size)
            result[batch] = _advance_points(points[batch, None], pull)[:, 0]
        return result
    return _advance_points(points, pull)


def _advance_points(points, pull):
    shape = points.shape
    points = points.reshape(-1, 1, 2)
    result = points.copy()
    height, width = pull.shape[:2]
    active = np.flatnonzero(
        (points[:, 0, 0] >= 0)
        & (points[:, 0, 0] < width)
        & (points[:, 0, 1] >= 0)
        & (points[:, 0, 1] < height)
    )
    if not active.size:
        return result.reshape(shape)
    points = points[active]
    estimate = points.copy()
    fallback = None
    for iteration in range(5):
        value = _sample(pull, estimate)
        if iteration == 0:
            fallback = points - value
        error = estimate + value - points
        moving = (error[:, 0, 0] != 0) | (error[:, 0, 1] != 0)
        remaining = np.count_nonzero(moving)
        if not remaining:
            result[active] = estimate
            return result.reshape(shape)
        # Exact solutions stay fixed in subsequent iterations. Compact only
        # when it saves enough work to offset gathering the active points.
        if remaining * 2 <= len(active):
            result[active[~moving]] = estimate[~moving]
            active = active[moving]
            points = points[moving]
            estimate = estimate[moving]
            fallback = fallback[moving]
            error = error[moving]
        dx = (_sample(pull, estimate + _X_STEP) - _sample(pull, estimate - _X_STEP)) / 2
        dy = (_sample(pull, estimate + _Y_STEP) - _sample(pull, estimate - _Y_STEP)) / 2
        a, b = 1 + dx[..., 0], dy[..., 0]
        c, d = dx[..., 1], 1 + dy[..., 1]
        determinant = a * d - b * c
        safe = np.abs(determinant) > 0.01
        divisor = np.where(safe, determinant, 1)
        step = np.stack(
            (
                (d * error[..., 0] - b * error[..., 1]) / divisor,
                (a * error[..., 1] - c * error[..., 0]) / divisor,
            ),
            axis=-1,
        )
        estimate -= np.clip(np.where(safe[..., None], step, error), -128, 128)
    residual = np.linalg.norm(estimate + _sample(pull, estimate) - points, axis=-1)
    result[active] = np.where((residual < 1)[..., None], estimate, fallback)
    return result.reshape(shape)


class Material:
    """Keep original RGBA and connected vertices even when triangles overlap.

    Visibility is a deterministic material ordering, not inferred scene depth.
    Colors are sampled from the original texture with nearest-neighbor sampling.
    The raster output is never used as the state for the next frame.
    """

    def __init__(self, path, placement, size, pixel_scale=(1, 1), backend=None):
        self._backend = backend if backend is not None and backend.is_cuda else None
        self.texture = load_texture(path)
        self.size = size
        height, width = self.texture.shape[:2]
        # Bound the mesh cost independently of source video resolution.
        columns = min(
            32, max(1, int(np.ceil(width * placement.scale * pixel_scale[0] / 16)))
        )
        rows = min(
            32, max(1, int(np.ceil(height * placement.scale * pixel_scale[1] / 16)))
        )
        u, v = np.meshgrid(
            np.linspace(-0.5, width - 0.5, columns + 1),
            np.linspace(-0.5, height - 0.5, rows + 1),
        )
        self.uv = np.stack((u, v), axis=-1).astype(np.float32)
        self.points = place_points(self.uv, placement, (width, height), pixel_scale)
        self.rest = self.points.copy()
        centered_rest = (self.rest - self.rest.mean(axis=(0, 1))).reshape(-1, 2)
        self._rest_inverse = np.linalg.pinv(centered_rest)
        self.recovery = placement.recovery
        ids = np.arange((rows + 1) * (columns + 1)).reshape(rows + 1, columns + 1)
        tl, tr, bl, br = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
        self.triangles = np.concatenate(
            (
                np.stack((tl, tr, br), -1).reshape(-1, 3),
                np.stack((tl, br, bl), -1).reshape(-1, 3),
            )
        )
        self.direction = np.array([1, 0], np.float32)

    def advance(self, field, strength=1):
        if strength == 0:
            return
        previous = self.points.copy()
        self.points = advance_points(previous, field, strength)
        movement = (self.points - previous).mean(axis=(0, 1))
        if np.linalg.norm(movement) > 0.01:
            self.direction = movement / np.linalg.norm(movement)
        # Follow the broad affine deformation instead of pushing a turned or
        # compressed sticker back to its original screen-space dimensions.
        centered = (self.points - self.points.mean(axis=(0, 1))).reshape(-1, 2)
        deformation = self._rest_inverse @ centered
        # Disjoint edge pairs keep the solver deterministic without shared writes.
        for _ in range(2):
            for axis in (0, 1):
                for parity in (0, 1):
                    first = [slice(None), slice(None)]
                    second = first.copy()
                    first[axis] = slice(parity, -1, 2)
                    second[axis] = slice(parity + 1, None, 2)
                    first, second = tuple(first), tuple(second)
                    edge = self.points[second] - self.points[first]
                    rest_edge = self.rest[second] - self.rest[first]
                    rest_length = np.linalg.norm(rest_edge, axis=-1, keepdims=True)
                    target_edge = rest_edge @ deformation
                    edge += (target_edge - edge) * self.recovery * 0.1
                    length = np.linalg.norm(edge, axis=-1, keepdims=True)
                    old_edge = previous[second] - previous[first]
                    old_length = np.linalg.norm(old_edge, axis=-1, keepdims=True)
                    old_direction = np.where(
                        old_length > 1e-6,
                        old_edge / np.maximum(old_length, 1e-6),
                        rest_edge / np.maximum(rest_length, 1e-6),
                    )
                    direction = np.where(
                        length > 1e-6,
                        edge / np.maximum(length, 1e-6),
                        old_direction,
                    )
                    # Preserve a tiny latent width even at a rasterized collapse.
                    target = np.maximum(rest_length * 0.02, length)
                    constrained_edge = direction * target
                    correction = (
                        constrained_edge - (self.points[second] - self.points[first])
                    ) * 0.5
                    self.points[first] -= correction
                    self.points[second] += correction

    def render(self):
        if self._backend is not None:
            return self._backend.material(self)
        width, height = self.size
        output = np.zeros((height, width, 4), np.float32)
        points, uv = self.points.reshape(-1, 2), self.uv.reshape(-1, 2)
        crop_low = np.maximum(np.ceil(points.min(axis=0)), 0).astype(int)
        crop_high = np.minimum(
            np.floor(points.max(axis=0)), (width - 1, height - 1)
        ).astype(int)
        if np.any(crop_high < crop_low):
            return output
        crop_width, crop_height = crop_high - crop_low + 1
        map_u = np.full((crop_height, crop_width), -1, np.float32)
        map_v = np.full((crop_height, crop_width), -1, np.float32)
        # The leading material side is visible when triangles overlap. Reversing
        # movement reverses this priority without deleting hidden triangles.
        priority = (
            self.rest.reshape(-1, 2)[self.triangles].mean(axis=1) @ self.direction
        )
        for triangle in self.triangles[np.argsort(priority, kind="stable")]:
            p = points[triangle]
            low = np.maximum(np.ceil(p.min(axis=0)), 0).astype(int)
            high = np.minimum(np.floor(p.max(axis=0)), (width - 1, height - 1)).astype(
                int
            )
            if np.any(high < low):
                continue
            e1, e2 = p[1] - p[0], p[2] - p[0]
            determinant = e1[0] * e2[1] - e1[1] * e2[0]
            if abs(determinant) < 1e-8:
                continue
            x, y = np.meshgrid(
                np.arange(low[0], high[0] + 1), np.arange(low[1], high[1] + 1)
            )
            x, y = x - p[0, 0], y - p[0, 1]
            s = (x * e2[1] - y * e2[0]) / determinant
            t = (e1[0] * y - e1[1] * x) / determinant
            inside = (s >= -1e-5) & (t >= -1e-5) & (s + t <= 1 + 1e-5)
            coords = uv[triangle]
            source = (
                coords[0]
                + s[..., None] * (coords[1] - coords[0])
                + t[..., None] * (coords[2] - coords[0])
            )
            region = np.s_[
                low[1] - crop_low[1] : high[1] - crop_low[1] + 1,
                low[0] - crop_low[0] : high[0] - crop_low[0] + 1,
            ]
            map_u[region][inside] = source[..., 0][inside].clip(
                0, self.texture.shape[1] - 1
            )
            map_v[region][inside] = source[..., 1][inside].clip(
                0, self.texture.shape[0] - 1
            )
        output[crop_low[1] : crop_high[1] + 1, crop_low[0] : crop_high[0] + 1] = (
            cv2.remap(
                self.texture,
                map_u,
                map_v,
                cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        )
        return output
