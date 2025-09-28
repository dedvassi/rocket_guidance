import json
import pytest
import sys
import re
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent / "utils"))
from config_loader import ConfigLoader

# --- Фикстуры для подготовки тестовых данных ---

@pytest.fixture
def base_config_data():
    """Возвращает словарь с корректными данными для config.json."""
    return {
        "rocket_file": "data/rocket.json",
        "target_file": "data/target.json",
        "current_file": "data/current.json",
        "output": {
            "save_plots": True,
            "save_logs": True,
            "plots_dir": "results/plots",
            "logs_dir": "results/logs"
        }
    }


@pytest.fixture
def rocket_data():
    """Возвращает словарь с корректными данными для rocket.json."""
    return {
        "name": "TestRocket-1",
        "mass_initial": 5000.0,
        "mass_dry": 1000.0,
        "Isp": 300.0,
        "g0": 9.80665,
        "angular_rate_limit_deg": 1.0,
        "time": {"t0": 336.38, "tf": 588.03, "dt": 1.0}
    }


@pytest.fixture
def target_data():
    """Возвращает словарь с корректными данными для target.json."""
    return {
        "r_target": [7000000.0, 0, 0],
        "v_target": [0, 7500.0, 0]
    }


@pytest.fixture
def current_data():
    """Возвращает словарь с корректными данными для current.json."""
    return {
        "r_current": [7000000.0, 0, 0],
        "v_current": [0, 7500.0, 0]
    }


@pytest.fixture
def create_correct_files(tmp_path, base_config_data, rocket_data, target_data, current_data):
    """
    Фикстура для создания полной и корректной структуры файлов
    во временной директории.
    """
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    # Создаем файлы с данными
    (data_dir / "rocket.json").write_text(json.dumps(rocket_data))
    (data_dir / "target.json").write_text(json.dumps(target_data))
    (data_dir / "current.json").write_text(json.dumps(current_data))

    # Обновляем пути в конфиге, чтобы они указывали на временные файлы
    config_data = base_config_data.copy()
    config_data["rocket_file"] = str(data_dir / "rocket.json")
    config_data["target_file"] = str(data_dir / "target.json")
    config_data["current_file"] = str(data_dir / "current.json")

    # Создаем config.json
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config_data))

    return config_path


# --- Тесты ---

def test_load_success(create_correct_files):
    """
    Тест "счастливого пути": все файлы корректны, загрузка должна пройти успешно.
    """
    config_path = create_correct_files
    loader = ConfigLoader(str(config_path))

    # Метод load() не должен вызывать исключений
    config, rocket, target, current = loader.load()

    assert config is not None
    assert rocket is not None
    assert target is not None
    assert current is not None
    assert rocket["name"] == "TestRocket-1"


def test_missing_config_file(tmp_path):
    """Тест: основной файл config.json отсутствует."""
    config_path = tmp_path / "non_existent_config.json"
    loader = ConfigLoader(str(config_path))

    # ИСПРАВЛЕНО: Используем re.escape для корректной обработки путей Windows
    expected_msg = re.escape(f"Файл конфигурации '{config_path}' не найден.")
    with pytest.raises(FileNotFoundError, match=expected_msg):
        loader.load()


def test_missing_data_file(create_correct_files):
    """Тест: отсутствует один из файлов данных (например, rocket.json)."""
    config_path = create_correct_files

    # Удаляем файл ракеты, чтобы спровоцировать ошибку
    with open(config_path) as f:
        config_data = json.load(f)
    rocket_path = Path(config_data["rocket_file"])
    rocket_path.unlink()

    loader = ConfigLoader(str(config_path))

    # ИСПРАВЛЕНО: Используем re.escape для корректной обработки путей Windows
    expected_msg = re.escape(f"Файл ракеты '{rocket_path}' не найден.")
    with pytest.raises(FileNotFoundError, match=expected_msg):
        loader.load()


def test_invalid_json_format(create_correct_files):
    """Тест: файл содержит невалидный JSON."""
    config_path = create_correct_files

    # Портим JSON в файле ракеты
    with open(config_path) as f:
        config_data = json.load(f)
    rocket_path = Path(config_data["rocket_file"])
    rocket_path.write_text("{'name': 'invalid_json',}")  # Невалидный JSON

    loader = ConfigLoader(str(config_path))

    with pytest.raises(json.JSONDecodeError):
        loader.load()


@pytest.mark.parametrize("missing_key", [
    "rocket_file", "target_file", "current_file", "output"
])
def test_config_missing_key(tmp_path, base_config_data, missing_key):
    """Тест: в config.json отсутствует один из обязательных ключей."""
    config_data = base_config_data.copy()
    del config_data[missing_key]  # Удаляем ключ для теста

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config_data))

    loader = ConfigLoader(str(config_path))

    with pytest.raises(KeyError, match=f"Отсутствует обязательный ключ '{missing_key}'"):
        loader.load()


@pytest.mark.parametrize("field, wrong_value", [
    ("mass_initial", "not-a-number"),
    ("name", 12345),
    ("time", "not-a-dict")
])
def test_rocket_wrong_data_type(create_correct_files, rocket_data, field, wrong_value):
    """Тест: в rocket.json неверный тип данных для одного из полей."""
    config_path = create_correct_files

    # Изменяем данные ракеты
    rocket_data[field] = wrong_value

    with open(config_path) as f:
        config_json = json.load(f)
    Path(config_json["rocket_file"]).write_text(json.dumps(rocket_data))

    loader = ConfigLoader(str(config_path))

    with pytest.raises(TypeError, match=f"поле '{field}' имеет неверный тип"):
        loader.load()


def test_target_missing_key(create_correct_files, target_data):
    """Тест: в target.json отсутствует ключ."""
    config_path = create_correct_files
    del target_data["r_target"]  # Удаляем ключ

    with open(config_path) as f:
        config_json = json.load(f)
    Path(config_json["target_file"]).write_text(json.dumps(target_data))

    loader = ConfigLoader(str(config_path))

    with pytest.raises(KeyError, match="отсутствует обязательное поле: 'r_target'"):
        loader.load()
