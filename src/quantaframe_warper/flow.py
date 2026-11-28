"""Dense optical flow guidance for cumulative codec warping."""

import tempfile
from pathlib import Path

import cv2
import numpy as np

from .frames import flow_size, read_gray
from .motion import vector_field


def consistent_pull(estimator, previous, current):
    """Compute current-to-previous flow and check its round trip."""
    backward = estimator.calc(current, previous, None)
    forward = estimator.calc(previous, current, None)
    height, width = current.shape
    y, x = np.mgrid[:height, :width].astype(np.float32)
    source_x = x + backward[..., 0]
    source_y = y + backward[..., 1]
    round_trip = backward + cv2.remap(forward, source_x, source_y, cv2.INTER_LINEAR)
    error = np.hypot(round_trip[..., 0], round_trip[..., 1])
    valid = (
        (error <= 1.0)
        & (source_x >= 0)
        & (source_x <= width - 1)
        & (source_y >= 0)
        & (source_y <= height - 1)
    )
    backward[~valid] = 0
    return backward, valid


def merge_fields(codec, flow, valid, blend):
    """Fill missing vectors first, then optionally blend covered pixels."""
    missing = np.isnan(codec[..., 0])
    codec[missing & ~valid] = 0
    cv2.copyTo(flow, (missing & valid).astype(np.uint8), codec)
    if blend:
        covered = ~missing & valid
        codec[covered] = (1 - blend) * codec[covered] + blend * flow[covered]
    return codec


class FlowGuide:
    """Session-local DIS estimates for full-resolution rendering."""

    def __init__(self, root, width, height, blend=0):
        self.root = root
        self.width, self.height = width, height
        self.flow_size = flow_size(width, height)
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.blend = blend
        self.last_gray = None

    def _gray(self, index):
        return read_gray(self.root, index, self.width, self.height)

    def _estimate(self, index):
        if self.last_gray is not None and self.last_gray[0] == index - 1:
            previous = self.last_gray[1]
        else:
            previous = self._gray(index - 1)
        current = self._gray(index)
        self.last_gray = index, current
        return consistent_pull(self.flow, previous, current)

    def _cached_flow(self, index):
        path = self.root / f"flow-{index}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as cached:
                flow, valid = cached["flow"], cached["valid"]
        else:
            flow, valid = self._estimate(index)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as output:
                    temporary = output.name
                    np.savez(output, flow=flow, valid=valid)
                Path(temporary).replace(path)
            finally:
                if temporary is not None:
                    Path(temporary).unlink(missing_ok=True)
        return flow, valid

    def motion_field(self, index, size, backend=None):
        flow, valid = self._cached_flow(index)
        vectors = np.load(self.root / f"{index}.npy", allow_pickle=False)
        if backend is not None and backend.is_cuda:
            return backend.motion_field(
                vectors, (self.width, self.height), size, flow, valid, self.blend
            )
        width, height = size
        if size != self.flow_size:
            flow = cv2.resize(flow, size, interpolation=cv2.INTER_LINEAR)
            flow[..., 0] *= width / self.flow_size[0]
            flow[..., 1] *= height / self.flow_size[1]
            # Accept interpolated flow only where the contributing samples agree.
            valid = (
                cv2.resize(
                    valid.astype(np.float32), size, interpolation=cv2.INTER_LINEAR
                )
                >= 1.0 - 1e-6
            )
        scale = (width / self.width, height / self.height)
        codec = vector_field(vectors, width, height, scale, missing=np.nan)
        return merge_fields(codec, flow, valid, self.blend)
