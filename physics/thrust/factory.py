# physics/thrust/factory.py
from typing import Callable
from .constant import constant_thrust
# from .variable import variable_thrust      # на будущее
# from .realistic import realistic_thrust

def get_thrust_model(name: str, **kwargs) -> Callable:
    """
    Возвращает функцию расчёта вектора тяги по имени модели.
    name: str - "constant", "variable", "realistic" и т.д.
    kwargs: дополнительные параметры (например T_CONST для constant)
    """
    name = name.lower()
    if name == "constant":
        T_CONST = kwargs.get("T_CONST", 200e3)
        return lambda state: constant_thrust(state, T_CONST)
    # elif name == "variable":
    #     return lambda state: variable_thrust(state, **kwargs)
    # elif name == "realistic":
    #     return lambda state: realistic_thrust(state, **kwargs)
    else:
        raise ValueError(f"Unknown thrust model: {name}")
