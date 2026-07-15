from __future__ import annotations

import importlib
import threading
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

import yaml


class PluginRegistry:
    def __init__(self, config_path: str | Path) -> None:
        self.config_path = Path(config_path)
        self._instances: dict[str, object] = {}
        self._modules: dict[str, ModuleType] = {}
        self._mtime_ns = -1
        self._lock = threading.RLock()

    def load(self) -> Mapping[str, object]:
        with self._lock:
            config = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
            definitions = config.get("plugins", {})
            loaded: dict[str, object] = {}
            modules: dict[str, ModuleType] = {}
            for role, dotted_path in definitions.items():
                module_name, class_name = str(dotted_path).rsplit(".", 1)
                module = importlib.import_module(module_name)
                engine_class = getattr(module, class_name)
                loaded[str(role)] = engine_class()
                modules[str(role)] = module
            self._instances = loaded
            self._modules = modules
            self._mtime_ns = self.config_path.stat().st_mtime_ns
            return dict(self._instances)

    def get(self, role: str) -> object:
        with self._lock:
            if not self._instances:
                self.load()
            if role not in self._instances:
                raise KeyError(f"Unknown plugin role: {role}")
            return self._instances[role]

    def reload(self) -> Mapping[str, object]:
        with self._lock:
            for module in self._modules.values():
                importlib.reload(module)
            return self.load()

    def reload_if_changed(self) -> bool:
        current = self.config_path.stat().st_mtime_ns
        if current == self._mtime_ns:
            return False
        self.reload()
        return True

    @property
    def roles(self) -> tuple[str, ...]:
        return tuple(sorted(self._instances))
