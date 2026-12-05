"""Service config loader with hot reload (config/service.yaml)."""

from __future__ import annotations

import hashlib
import os
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("SERVICE_CONFIG", ROOT / "config" / "service.yaml"))


@dataclass
class Release:
    stable: str = "v1"
    canary: str | None = None
    canary_weight: float = 0.0

    def pick(self, session_id: str) -> tuple[str, str]:
        """(prompt_version, track) for a session. Stable hash, so a session never switches."""
        if self.canary and self.canary_weight > 0:
            bucket = int(hashlib.sha256(session_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            if bucket < self.canary_weight:
                return self.canary, "canary"
        return self.stable, "stable"


@dataclass
class ServiceConfig:
    release: Release = field(default_factory=Release)
    default_model: str = "prompt"
    fallbacks: list[str] = field(default_factory=list)
    limits: dict = field(default_factory=dict)
    budget: dict = field(default_factory=dict)

    def limit(self, key: str, default):
        return self.limits.get(key, default)

    @classmethod
    def from_dict(cls, d: dict) -> "ServiceConfig":
        rel = Release(**(d.get("release") or {}))
        if not 0.0 <= rel.canary_weight <= 1.0:
            raise ValueError("canary_weight must be between 0 and 1")
        return cls(release=rel, default_model=d.get("default_model", "prompt"),
                   fallbacks=list(d.get("fallbacks") or []), limits=dict(d.get("limits") or {}),
                   budget=dict(d.get("budget") or {}))


class ConfigWatcher:
    """Re-reads the YAML when its mtime changes. A broken edit keeps the last good config."""

    def __init__(self, path: Path = CONFIG_PATH):
        self.path = Path(path)
        self._mtime = None
        self._config = ServiceConfig()
        self.last_error: str | None = None
        self._lock = threading.Lock()
        self.get()

    def get(self) -> ServiceConfig:
        with self._lock:
            try:
                mtime = self.path.stat().st_mtime
            except FileNotFoundError:
                self.last_error = f"{self.path} not found"
                return self._config
            if mtime != self._mtime:
                try:
                    self._config = ServiceConfig.from_dict(yaml.safe_load(self.path.read_text()) or {})
                    self.last_error = None
                except Exception as e:  # noqa: BLE001
                    self.last_error = f"config reload failed, keeping previous: {e}"
                self._mtime = mtime
            return self._config


def git_sha() -> str:
    if os.environ.get("GIT_SHA"):
        return os.environ["GIT_SHA"]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"
