"""CPU reference operations and an optional NVIDIA CUDA implementation."""

import logging
from pathlib import Path

import cv2
import numpy as np

from .motion import composite, warp

LOG = logging.getLogger(__name__)


class CPUBackend:
    name = "cpu"
    is_cuda = False
    errors = ()
    upload = staticmethod(lambda pixels: pixels)
    warp = staticmethod(warp)
    composite = staticmethod(composite)

    @staticmethod
    def smooth_field(field, sigma_x, sigma_y):
        return cv2.GaussianBlur(field, (0, 0), sigma_x, sigmaY=sigma_y)


class CUDAField:
    def __init__(self, backend, data):
        self.backend = backend
        self.data = data

    def advance_points(self, points, strength):
        cp = self.backend.cp
        height, width = self.data.shape[:2]
        uploaded = cp.asarray(points)
        output = cp.empty_like(uploaded)
        self.backend.launch(
            "advance_vertices",
            points.size // 2,
            uploaded,
            self.data,
            output,
            points.size // 2,
            width,
            height,
            np.float32(strength),
        )
        return cp.asnumpy(output)


class CUDABackend:
    name = "cuda"
    is_cuda = True

    def __init__(self):
        import cupy as cp

        self.cp = cp
        self.errors = (
            cp.cuda.memory.OutOfMemoryError,
            cp.cuda.runtime.CUDARuntimeError,
        )
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("No CUDA device is available")
        self.module = cp.RawModule(
            code=Path(__file__).with_name("cuda_kernels.cu").read_text(),
            options=("--std=c++11", "--fmad=false"),
        )
        # Compile and execute before accepting this backend. A driver alone is
        # insufficient when the optional compiler/runtime is missing.
        self.warp(
            cp.zeros((1, 1, 4), cp.float32),
            CUDAField(self, cp.zeros((1, 1, 2), cp.float32)),
            1,
        )
        cp.cuda.get_current_stream().synchronize()

    def launch(self, name, count, *args, blocks=None):
        args = tuple(np.int32(value) if type(value) is int else value for value in args)
        self.module.get_function(name)(
            ((count + 255) // 256 if blocks is None else blocks,), (256,), args
        )

    def upload(self, pixels):
        return self.cp.asarray(pixels)

    def warp(self, layer, field, strength):
        height, width = layer.shape[:2]
        output = self.cp.empty_like(layer)
        self.launch(
            "warp_rgba",
            width * height,
            layer,
            field.data,
            output,
            width,
            height,
            np.float32(strength),
        )
        return output

    def composite(self, background, layers):
        cp = self.cp
        result = cp.asarray(background).astype(cp.float32) / cp.float32(255)
        count = background.shape[0] * background.shape[1]
        for layer in layers:
            self.launch("composite_layer", count, layer, result, count)
        return cp.asnumpy(cp.rint(result * 255).clip(0, 255).astype(cp.uint8))

    def motion_field(self, vectors, source_size, size, flow=None, valid=None, blend=0):
        cp = self.cp
        width, height = size
        owner = cp.zeros((height, width), cp.int32)
        displacements = np.zeros((len(vectors) + 1, 2), np.float32)
        if len(vectors):
            if np.any(vectors["source"] >= 0):
                raise ValueError("Analysis contains a future reference")
            if np.any(vectors["motion_scale"] <= 0):
                raise ValueError("Invalid codec motion scale")
            sx, sy = width / source_size[0], height / source_size[1]
            x = vectors["dst_x"].astype(np.int32) - vectors["w"] // 2
            y = vectors["dst_y"].astype(np.int32) - vectors["h"] // 2
            boxes = np.stack(
                (
                    np.ceil(x * sx).clip(0, width),
                    np.ceil((x + vectors["w"]) * sx).clip(0, width),
                    np.ceil(y * sy).clip(0, height),
                    np.ceil((y + vectors["h"]) * sy).clip(0, height),
                ),
                axis=-1,
            ).astype(np.int32)
            displacements[1:, 0] = vectors["motion_x"] / vectors["motion_scale"] * sx
            displacements[1:, 1] = vectors["motion_y"] / vectors["motion_scale"] * sy
            self.launch(
                "codec_owners",
                0,
                cp.asarray(boxes),
                owner,
                width,
                height,
                blocks=len(vectors),
            )
        output = cp.empty((height, width, 2), cp.float32)
        if flow is None:
            flow = np.zeros((1, 1, 2), np.float32)
            valid = np.zeros((1, 1), np.uint8)
            has_flow = 0
        else:
            has_flow = 1
        self.launch(
            "hybrid_field",
            width * height,
            owner,
            cp.asarray(displacements),
            cp.asarray(flow),
            cp.asarray(valid, dtype=cp.uint8),
            output,
            width,
            height,
            flow.shape[1],
            flow.shape[0],
            has_flow,
            np.float32(blend),
        )
        return CUDAField(self, output)

    def smooth_field(self, field, sigma_x, sigma_y):
        from cupyx.scipy.ndimage import gaussian_filter

        # Mirror at the frame boundary and leave the displacement channels separate.
        smoothed = gaussian_filter(field.data, (sigma_y, sigma_x, 0), mode="mirror")
        return CUDAField(self, smoothed)

    def material(self, material):
        cp = self.cp
        if not hasattr(material, "_cuda_texture"):
            material._cuda_texture = cp.asarray(material.texture)
        priority = (
            material.rest.reshape(-1, 2)[material.triangles].mean(axis=1)
            @ material.direction
        )
        triangles = material.triangles[np.argsort(priority, kind="stable")]
        vertices = np.concatenate((material.points, material.uv), axis=-1).reshape(
            -1, 4
        )
        data = cp.asarray(vertices[triangles])
        width, height = material.size
        owner = cp.full((height, width), -1, cp.int32)
        self.launch(
            "triangle_owners", 0, data, owner, width, height, blocks=len(triangles)
        )
        output = cp.empty((height, width, 4), cp.float32)
        self.launch(
            "texture_rgba",
            width * height,
            data,
            owner,
            material._cuda_texture,
            output,
            width,
            height,
            material.texture.shape[1],
            material.texture.shape[0],
        )
        return output

    def pixels(self, pixels):
        cp = self.cp
        width, height = pixels.size
        if not hasattr(pixels, "_cuda_colors"):
            pixels._cuda_colors = cp.asarray(pixels.colors)
            pixels._cuda_start = cp.asarray(pixels.start)
        owner = cp.zeros((height, width), cp.uint64)
        if len(pixels.points):
            self.launch(
                "pixel_owners",
                len(pixels.points),
                cp.asarray(pixels.points),
                pixels._cuda_start,
                owner,
                len(pixels.points),
                width,
                height,
                np.float32(pixels.direction[0]),
                np.float32(pixels.direction[1]),
            )
        output = cp.empty((height, width, 4), cp.float32)
        self.launch(
            "pixel_rgba",
            width * height,
            owner,
            pixels._cuda_colors,
            output,
            width * height,
        )
        return output


def get_backend(mode):
    if mode not in ("auto", "cpu", "cuda"):
        raise ValueError("Backend must be auto, cpu or cuda")
    if mode != "cpu":
        try:
            return CUDABackend()
        except Exception as error:
            if mode == "cuda":
                raise RuntimeError(f"CUDA backend unavailable: {error}") from error
            LOG.info("CUDA unavailable, using CPU: %s", error)
    return CPUBackend()
