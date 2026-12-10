"""Registry of provider types, mirroring the assertion registry.

Plugins listed in a suite's ``plugins:`` can register their own provider types::

    from promptcheck.providers import Provider, register_provider

    @register_provider("my_gateway")
    class GatewayProvider(Provider):
        ...
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from promptcheck.providers.base import Provider

P = TypeVar("P", bound=type[Provider])

_REGISTRY: dict[str, type[Provider]] = {}


def register_provider(type_name: str, *, override: bool = False) -> Callable[[P], P]:
    """Class decorator registering a :class:`Provider` subclass under ``type_name``."""
    if not type_name:
        raise ValueError("provider type name must not be empty")

    def decorator(cls: P) -> P:
        if not (isinstance(cls, type) and issubclass(cls, Provider)):
            raise TypeError(f"{cls!r} is not a subclass of promptcheck.providers.Provider")
        existing = _REGISTRY.get(type_name)
        if existing is not None and existing is not cls and not override:
            raise ValueError(
                f"provider type {type_name!r} is already registered; "
                "pass override=True to replace it"
            )
        _REGISTRY[type_name] = cls
        return cls

    return decorator


def unregister_provider(type_name: str) -> None:
    """Remove a provider type (mainly useful in tests)."""
    _REGISTRY.pop(type_name, None)


def get_provider_type(type_name: str) -> type[Provider]:
    """Look up a provider class, raising ``KeyError`` that lists the known types."""
    try:
        return _REGISTRY[type_name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"unknown provider type {type_name!r} (known: {known})") from None


def available_providers() -> dict[str, type[Provider]]:
    """A copy of the registry, keyed by provider type."""
    return dict(sorted(_REGISTRY.items()))
