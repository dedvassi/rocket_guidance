# loaders/config_loader.py
from pathlib import Path
import json
from models.config import AppConfig
from models.rocket import Rocket
from models.orbit import StateVector, OrbitTarget


class ConfigLoader:
    def __init__(self, config_path: str):
        self.config_path = Path(config_path)

    def load(self):
        # Загружаем AppConfig
        cfg = AppConfig.from_file(self.config_path)

        # Ракета
        rocket = Rocket.from_file(cfg.rocket_file)

        # Цель
        with open(cfg.target_file, "r", encoding="utf-8") as f:
            target = OrbitTarget.from_dict(json.load(f))

        # Начальное состояние
        with open(cfg.initial_file, "r", encoding="utf-8") as f:
            state = StateVector.from_dict(json.load(f))

        return cfg, rocket, target, state
