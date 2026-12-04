"""Engine registry.

The runner asks the registry for an engine by name. Registering a new
implementation does not require edits to the metric or dataset code.
"""

from collections.abc import Callable
from typing import Any

from whisper_realtime.engines.base import AsrEngine

EngineFactory = Callable[..., AsrEngine]

_FACTORIES: dict[str, EngineFactory] = {}


def register_engine(name: str) -> Callable[[EngineFactory], EngineFactory]:
    """Register a factory under ``name``.

    The factory is usually the engine class. Construction arguments belong to
    that class; the benchmark only requires the ``AsrEngine`` methods.
    """

    def decorator(factory: EngineFactory) -> EngineFactory:
        if name in _FACTORIES:
            raise ValueError(f"engine {name!r} is already registered")
        _FACTORIES[name] = factory
        return factory

    return decorator


def create_engine(name: str, **kwargs: Any) -> AsrEngine:
    """Build a registered engine."""
    try:
        factory = _FACTORIES[name]
    except KeyError:
        known = ", ".join(sorted(_FACTORIES)) or "(none)"
        raise KeyError(f"unknown engine {name!r}; known engines: {known}") from None
    return factory(**kwargs)


def available_engines() -> tuple[str, ...]:
    """Names that ``create_engine`` currently accepts."""
    return tuple(sorted(_FACTORIES))
