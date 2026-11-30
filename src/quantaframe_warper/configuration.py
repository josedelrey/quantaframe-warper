"""Validated in-memory editing settings."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field


def _keys(data, allowed):
    if not isinstance(data, dict) or set(data) - set(allowed):
        raise ValueError(f"Expected mapping with keys: {', '.join(allowed)}")


def _integer(name, value, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(name, value, minimum=None, maximum=None):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be finite")
    if (
        minimum is not None
        and value < minimum
        or maximum is not None
        and value > maximum
    ):
        raise ValueError(f"{name} outside allowed range")


@dataclass(frozen=True)
class Placement:
    asset: str
    start: int = 0
    duration: int = 120
    x: float = 0
    y: float = 0
    scale: float = 1
    rotation: float = 0
    strength: float = 1
    transport: str = "warp"
    recovery: float = 0.15
    viscosity: float = 0.55
    cohesion: float = 0.25
    inertia: float = 0.2
    paint_recovery: float = 0
    paint_coverage: str = "particles"
    paint_layers: int = 1
    brightness: float = 0
    contrast: float = 1
    saturation: float = 1
    hue: float = 0
    opacity: float = 1

    def __post_init__(self):
        if not isinstance(self.asset, str) or not self.asset:
            raise ValueError("asset must name an imported PNG")
        _integer("start", self.start, 0)
        _integer("duration", self.duration, 1)
        _integer("paint_layers", self.paint_layers, 1)
        if self.paint_layers > 8:
            raise ValueError("paint_layers must be at most 8")
        for name in ("x", "y", "rotation", "strength"):
            _number(name, getattr(self, name))
        _number("scale", self.scale, 0.001, 100)
        _number("strength", self.strength, -20, 20)
        if self.transport not in ("warp", "material", "pixels", "paint"):
            raise ValueError("transport must be warp, material, pixels or paint")
        if self.paint_coverage not in ("particles", "motion"):
            raise ValueError("paint_coverage must be particles or motion")
        _number("brightness", self.brightness, -1, 1)
        _number("contrast", self.contrast, 0, 2)
        _number("saturation", self.saturation, 0, 2)
        _number("hue", self.hue, -180, 180)
        _number("opacity", self.opacity, 0, 1)
        for name in ("recovery", "viscosity", "cohesion", "inertia", "paint_recovery"):
            _number(name, getattr(self, name), 0, 1)


@dataclass(frozen=True)
class Project:
    video: str
    assets: dict[str, str] = field(default_factory=dict)
    placements: tuple[Placement, ...] = ()
    version: int = 1

    def __post_init__(self):
        if type(self.version) is not int or self.version != 1:
            raise ValueError("Unsupported project version")
        if not isinstance(self.video, str) or not self.video:
            raise ValueError("video must be a path")
        if not isinstance(self.assets, dict) or any(
            not isinstance(k, str) or not k or not isinstance(v, str) or not v
            for k, v in self.assets.items()
        ):
            raise ValueError("assets must map names to PNG paths")
        for placement in self.placements:
            if (
                not isinstance(placement, Placement)
                or placement.asset not in self.assets
            ):
                raise ValueError("Each placement must reference an imported asset")

    @classmethod
    def from_dict(cls, data):
        _keys(data, ("version", "video", "assets", "placements"))
        data = dict(data)
        items = data.get("placements", [])
        if not isinstance(items, list):
            raise ValueError("placements must be a list")
        placements = []
        for item in items:
            _keys(item, Placement.__dataclass_fields__)
            if "asset" not in item:
                raise ValueError("Placement requires asset")
            placements.append(Placement(**item))
        data["placements"] = tuple(placements)
        if "video" not in data:
            raise ValueError("Project requires video")
        project = cls(**data)
        return project

    def to_dict(self):
        data = asdict(self)
        data["placements"] = list(data["placements"])
        return data
