"""Hardware H.264 export with a software fallback and unchanged source timing."""

import logging
from functools import lru_cache

import av

LOG = logging.getLogger(__name__)
ENCODER_OPTIONS = {
    "libx264": {"crf": "18", "preset": "medium"},
    "h264_nvenc": {"preset": "p4", "rc": "vbr", "cq": "18", "b": "0", "bf": "0"},
}


@lru_cache(maxsize=16)
def select_encoder(mode, width, height, fps, time_base):
    if mode not in ("auto", "libx264", "h264_nvenc"):
        raise ValueError("Encoder must be auto, libx264 or h264_nvenc")
    if mode == "libx264":
        return mode
    try:
        context = av.CodecContext.create("h264_nvenc", "w")
        context.width, context.height = width, height
        context.pix_fmt = "yuv420p"
        context.framerate, context.time_base = fps, time_base
        context.options = ENCODER_OPTIONS["h264_nvenc"].copy()
        context.open()
    except Exception as error:
        if mode == "h264_nvenc":
            raise RuntimeError(f"NVENC unavailable: {error}") from error
        LOG.info("NVENC unavailable, using libx264: %s", error)
        return "libx264"
    return "h264_nvenc"
