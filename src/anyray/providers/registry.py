"""Provider Registry — dynamic, on-demand provider registration and discovery."""

from __future__ import annotations

import importlib
import logging
from typing import Any

from anyray.providers.protocol import CloudProvider

log = logging.getLogger(__name__)


class ProviderRegistry:
    """
    Manages registered CloudProvider instances. Zero providers is valid (static-only mode).
    Providers can be registered programmatically or loaded from TOML config.
    """

    def __init__(self) -> None:
        self._providers: dict[str, CloudProvider] = {}

    def register(self, provider: CloudProvider) -> None:
        if not isinstance(provider, CloudProvider):
            raise TypeError(
                f"{type(provider).__name__} does not satisfy CloudProvider Protocol"
            )
        name = provider.name
        if name in self._providers:
            raise ValueError(f"Provider '{name}' is already registered")
        self._providers[name] = provider
        log.info(f"Provider registered: {name}")

    def unregister(self, name: str) -> None:
        if name not in self._providers:
            raise KeyError(f"Provider '{name}' is not registered")
        del self._providers[name]
        log.info(f"Provider unregistered: {name}")

    def get(self, name: str) -> CloudProvider:
        if name not in self._providers:
            raise KeyError(f"Provider '{name}' is not registered")
        return self._providers[name]

    def list_all(self) -> list[CloudProvider]:
        return list(self._providers.values())

    def list_names(self) -> list[str]:
        return list(self._providers.keys())

    @property
    def count(self) -> int:
        return len(self._providers)

    def load_from_config(self, providers_config: dict[str, Any]) -> None:
        """
        Load providers from config dict. Each entry should have 'module' key
        pointing to a fully-qualified class name, plus any init kwargs.

        Example config entry:
            {"module": "anyray.providers.backends.autodl.AutoDLProvider", "token": "xxx"}
        """
        for provider_name, cfg in providers_config.items():
            module_path = cfg.get("module")
            if not module_path:
                log.warning(f"Provider '{provider_name}' has no 'module' key, skipping")
                continue

            parts = module_path.rsplit(".", 1)
            if len(parts) != 2:
                log.error(f"Invalid module path for '{provider_name}': {module_path}")
                continue

            module_name, class_name = parts
            init_kwargs = {k: v for k, v in cfg.items() if k != "module"}

            try:
                mod = importlib.import_module(module_name)
                cls = getattr(mod, class_name)
                instance = cls(**init_kwargs)
                self.register(instance)
            except Exception:
                log.exception(f"Failed to load provider '{provider_name}' from {module_path}")
