from pathlib import Path

from src.config import load_config


def test_load_config_reads_seed_and_paths():
    cfg = load_config(Path("config.yaml"))
    assert cfg["seed"] == 42
    assert cfg["ecfp"]["n_bits"] == 2048
