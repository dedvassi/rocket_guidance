# physics/gravity/factory.py
from typing import Callable
from .central import central_gravity
# from .j2 import j2_gravity      # на будущее
# from .spherical import sph_gravity

def get_gravity_model(name: str) -> Callable:
    """
    Возвращает функцию вычисления ускорения гравитации по имени модели.
    name: str - "central", "j2", "spherical" и т.д.
    """
    name = name.lower()
    if name == "central":
        return central_gravity
    # elif name == "j2":
    #     return j2_gravity
    # elif name == "spherical":
    #     return sph_gravity
    else:
        raise ValueError(f"Unknown gravity model: {name}")
