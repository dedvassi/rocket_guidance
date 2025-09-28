# models/orbit.py
from dataclasses import dataclass, field, asdict
from typing import Sequence, Dict, Any, Optional
import numpy as np

def _to_vector(x, name: str):
    arr = np.asarray(x, dtype=float)
    if arr.shape != (3,):
        raise ValueError(f"{name} must be a 3-element vector")
    return arr


@dataclass
class StateVector:
    r: np.ndarray
    v: np.ndarray
    mass: float  # теперь обязательна
    theta: float = 0.0
    psi: float = 0.0

    def __post_init__(self):
        self.r = _to_vector(self.r, "r")
        self.v = _to_vector(self.v, "v")

        # if not isinstance(self.mass, (int, float)) or self.mass <= 0:
        #     raise ValueError("mass must be a positive number")

        self.theta = float(self.theta)
        self.psi = float(self.psi)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StateVector":
        r = d.get("r_initial") or d.get("r") or d.get("position")
        v = d.get("v_initial") or d.get("v") or d.get("velocity")
        if r is None or v is None:
            raise KeyError("State dict must contain 'r_initial' and 'v_initial' (or 'r'/'v')")
        return cls(r=np.array(r, dtype=float),
                   v=np.array(v, dtype=float),
                   mass=d.get("mass_initial"),
                   theta=d.get("theta_initial", 0.0),
                   psi=d.get("psi_initial", 0.0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "r_initial": self.r.tolist(),
            "v_initial": self.v.tolist(),
            "mass": self.mass,
            "theta": self.theta,
            "psi": self.psi
        }

    def copy(self) -> "StateVector":
        return StateVector(r=self.r.copy(), v=self.v.copy(), mass=self.mass, theta=self.theta, psi=self.psi)

    def norm_r(self) -> float:
        return float(np.linalg.norm(self.r))

    def norm_v(self) -> float:
        return float(np.linalg.norm(self.v))

    def angular_momentum(self) -> np.ndarray:
        return np.cross(self.r, self.v)

    def specific_energy(self, mu: float) -> float:
        return 0.5 * np.dot(self.v, self.v) - mu / np.linalg.norm(self.r)


@dataclass
class OrbitTarget:
    r_target: np.ndarray
    v_target: np.ndarray

    def __post_init__(self):
        self.r_target = _to_vector(self.r_target, "r_target")
        self.v_target = _to_vector(self.v_target, "v_target")

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "OrbitTarget":
        if "r_target" not in d or "v_target" not in d:
            raise KeyError("target dict must contain 'r_target' and 'v_target'")
        return cls(r_target=np.array(d["r_target"], dtype=float),
                   v_target=np.array(d["v_target"], dtype=float))

    def to_dict(self) -> Dict[str, Any]:
        return {"r_target": self.r_target.tolist(), "v_target": self.v_target.tolist()}
