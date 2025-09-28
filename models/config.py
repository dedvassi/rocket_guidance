# models/config.py
from dataclasses import dataclass
from pathlib import Path
import json
from typing import Any, Dict


@dataclass
class OutputConfig:
    save_plots: bool
    save_logs: bool
    plots_dir: str
    logs_dir: str


@dataclass
class AppConfig:
    rocket_file: str
    target_file: str
    initial_file: str
    output: OutputConfig

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppConfig":
        if not isinstance(data, dict):
            raise TypeError("config data must be a dict")
        req = ["rocket_file", "target_file", "initial_file", "output"]
        for k in req:
            if k not in data:
                raise KeyError(f"missing '{k}' in config")

        out = data["output"]
        out_req = ["save_plots", "save_logs", "plots_dir", "logs_dir"]
        for k in out_req:
            if k not in out:
                raise KeyError(f"missing '{k}' in config.output")

        output = OutputConfig(
            save_plots=bool(out["save_plots"]),
            save_logs=bool(out["save_logs"]),
            plots_dir=str(out["plots_dir"]),
            logs_dir=str(out["logs_dir"]),
        )

        return cls(
            rocket_file=str(data["rocket_file"]),
            target_file=str(data["target_file"]),
            initial_file=str(data["initial_file"]),
            output=output
        )

    @classmethod
    def from_file(cls, path: str) -> "AppConfig":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            d = json.load(f)
        return cls.from_dict(d)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rocket_file": self.rocket_file,
            "target_file": self.target_file,
            "initial_file": self.initial_file,
            "output": {
                "save_plots": self.output.save_plots,
                "save_logs": self.output.save_logs,
                "plots_dir": self.output.plots_dir,
                "logs_dir": self.output.logs_dir
            }
        }
