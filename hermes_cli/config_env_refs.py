"""Where a config ``${VAR}`` / ``${env:VAR}`` reference takes its value.

Profile secret scopes and multiplexing live in ``agent.secret_scope``, which the installer's tail
does not ship. A process that never loaded it has no scope bound and is not multiplexed, so its
refs read ``os.environ`` without importing it.
"""

from __future__ import annotations

import functools
import os
import sys
from contextlib import nullcontext
from typing import Any, Callable, Optional, TypeVar, cast

_F = TypeVar("_F", bound=Callable[..., Any])

_DOTENV_CACHE: tuple[Any, dict[str, str]] = (None, {})


def _unscoped_dotenv() -> dict[str, str]:
    """The current home's ``.env`` values, for the UNSCOPED ref lookup only (carried f44faeea0e).

    At startup ``load_hermes_dotenv`` publishes ``.env`` secrets into the secret source instead
    of ``os.environ`` (they must not leak into every child process), so an unscoped read — the
    cron ticker loading config on a timer — used to miss and re-log "keeping the literal
    placeholder" on every tick while the key sat in ``.env``. A BOUND scope stays fail-closed
    (#84079 / #148606): this fallback runs only when no scope is bound.
    """
    global _DOTENV_CACHE
    try:
        # lazy import: hermes_cli.config imports THIS module at its top, so a top-level
        # import of config here would be a cycle.
        from hermes_cli.config import get_env_path, load_env
        path = get_env_path()
        st = path.stat()
        sig: Any = (str(path), st.st_mtime_ns, st.st_size)
        cached_sig, cached = _DOTENV_CACHE
        if cached_sig == sig:
            return cached
        values = dict(load_env() or {})
        _DOTENV_CACHE = (sig, values)
        return values
    except Exception:
        return {}


def _unscoped_dotenv_value(name: str) -> Optional[str]:
    return _unscoped_dotenv().get(name)


def _env_ref_lookup(name: str) -> Optional[str]:
    """Resolve the env var behind a ``${VAR}`` / ``${env:VAR}`` ref — plain ``os.environ`` outside
    a profile secret scope (legacy behavior for the default profile).
    Inside a scope (a multiplexed gateway turn, a secondary profile's config load, a cron job) the read goes
    through ``agent.secret_scope.get_secret``: under multiplexing a miss is a miss, never another profile's
    ``os.environ`` value (#84079). Unscoped under multiplexing, a served profile's ref (home override naming
    another home: cron recovery, log routing, sqlite settings) takes that profile's own value, and a name it
    does not hold stays unexpanded like ``get_secret`` fails closed, never the launch value (#133044, #141266).
    Globals still read ``os.environ``."""
    ss = sys.modules.get("agent.secret_scope")
    if ss is None or ss.current_secret_scope() is None:
        if ss is not None and ss.is_multiplex_active() and not ss._is_global_env(name) and (
                ss.override_names_routed_home()):
            return ss.override_home_secret(name)
        val = os.environ.get(name)
        return val if val is not None else _unscoped_dotenv_value(name)
    return ss.get_secret(name)


def one_override_scope_per_read(read: _F) -> _F:
    """Run a whole config read (expansion, env snapshot, cache-hit check) under one
    ``override_scope_read``: a served profile's secret scope is built once per read, not per ref."""

    @functools.wraps(read)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        ss = sys.modules.get("agent.secret_scope")
        with ss.override_scope_read() if ss is not None else nullcontext():
            return read(*args, **kwargs)

    return cast(_F, wrapper)
