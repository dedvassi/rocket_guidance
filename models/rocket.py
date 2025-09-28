# models/rocket.py
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json
from typing import Dict, Any
import numpy as np


@dataclass
class Rocket:
    name: str
    mass_dry: float
    Tmax: float
    Isp: float
    g0: float = 9.80665
    angular_rate_limit_deg: float = 1.0
    time: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        # Проверки и приведения типов
        if not isinstance(self.name, str):
            raise TypeError("name must be a string")
        for fld in ("mass_dry", "Isp", "g0", "angular_rate_limit_deg"):
            val = getattr(self, fld)
            if not isinstance(val, (int, float)):
                raise TypeError(f"{fld} must be a number")
            if fld in ("mass_dry", "Isp", "g0") and val <= 0:
                raise ValueError(f"{fld} must be > 0")

        if "t0" not in self.time or "tf" not in self.time or "dt" not in self.time:
            raise KeyError("time must contain t0, tf, dt")

        # нормализуем angular_rate_limit в градусах (храним как float)
        self.angular_rate_limit_deg = float(self.angular_rate_limit_deg)

    @property
    def angular_rate_limit_rad(self) -> float:
        """Ограничение угловой скорости в радиан/с."""
        return np.deg2rad(self.angular_rate_limit_deg)

    def mass_flow_rate(self, thrust: float) -> float:
        """
        Возвращает расход массы (kg/s) при заданной тяге T (Н),
        используя mdot = T / (Isp * g0).
        Если thrust == 0 -> 0.
        """
        if thrust is None:
            raise ValueError("thrust must be provided to compute mass flow rate")
        if thrust <= 0:
            return 0.0
        return float(thrust) / (self.Isp * self.g0)

    @classmethod
    def from_file(cls, path: str) -> "Rocket":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Rocket file not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(**d)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
