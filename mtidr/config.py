"""Load an experiment configuration (YAML) into a nested, attribute-style object.

Relative paths in the configuration are resolved against the repository root,
so the scripts can be launched from any working directory.
"""
import os
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Keys whose values are paths (resolved against REPO_ROOT when relative).
_PATH_KEYS = {'train_dir', 'test_file', 'noise_file', 'output_dir', 'pretrained', 'init_from'}


def _resolve(path):
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


class Config:
    """Nested dictionary with attribute access (cfg.training.lr)."""

    def __init__(self, dictionary):
        for key, value in dictionary.items():
            if isinstance(value, dict):
                value = Config(value)
            elif key in _PATH_KEYS and isinstance(value, str):
                value = _resolve(value)
            elif key in _PATH_KEYS and isinstance(value, list):
                value = [_resolve(v) for v in value]
            setattr(self, key, value)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def to_dict(self):
        return {k: (v.to_dict() if isinstance(v, Config) else v) for k, v in self.__dict__.items()}


def load_config(path):
    with open(path, 'r') as f:
        cfg = Config(yaml.safe_load(f))
    if cfg.method not in ('IDR', 'MTIDR'):
        raise ValueError(f"method must be 'IDR' or 'MTIDR', got {cfg.method!r}")
    if cfg.data.noise_source not in ('patch', 'file'):
        raise ValueError(f"data.noise_source must be 'patch' or 'file', got {cfg.data.noise_source!r}")
    return cfg
