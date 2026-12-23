"""Patches that make ALFWorld usable inside a verl Ray worker.

Three independent problems have to be fixed, otherwise concurrent ALFWorld envs
inside one worker process corrupt each other or crawl:

1. **TatSu parsers** - TextWorld ships module level TatSu parsers::

       textworld.logic._PARSER
       textworld.envs.pddl.logic._PARSER
       textworld.envs.pddl.textgen._PARSER
       textworld.textgen._PARSER

   In TatSu 5.x a ``Parser`` *is* a ``ParseContext``: the rule stack, the state
   stack and the memoization caches live on the parser instance.  A shared
   parser corrupts itself when two threads parse at the same time (symptom:
   ``IndexError: pop from empty list``).  ALFWorld re-derives the action
   grammar on **every** env step, so this hits immediately.
   -> every thread gets its own parser instance.

2. **fast-downward's PDDL translator** - ``fast_downward.pddl2sas`` uses module
   level state inside ``fast_downward.translate`` and is *not* re-entrant
   (symptom: ``KeyError: (13, 0)`` in ``build_sas_operator``).  It is called
   once per game load and twice per episode reset.
   -> the translation is serialized with a lock and memoized per
   (domain, problem, optimize) so it happens once per game instead of once
   per reset.

3. **speed** - one ALFWorld env step spends ~95% of its time inside TatSu:
   every step re-parses the (already resolved) action templates and deep
   copies the whole derivation context.
   -> the template parse is memoized and the context copy is shallow.
   Together this cuts a step from ~90ms to ~25ms.

All patches are idempotent and must be applied before any env is created.
"""

from __future__ import annotations

import copy
import threading
from collections import OrderedDict
from typing import Any, Callable

_APPLIED = False

# module path -> attribute holding the module level parser
_TATSU_TARGETS = (
    ("textworld.logic", "_PARSER"),
    ("textworld.envs.pddl.logic", "_PARSER"),
    ("textworld.envs.pddl.textgen", "_PARSER"),
    ("textworld.textgen", "_PARSER"),
)

# number of memoized PDDL translations kept per process
_PDDL_CACHE_SIZE = 32

# number of memoized grammar template parses kept per process
_PARSE_CACHE_SIZE = 4096


class _ThreadLocalParser:
    """Proxy that forwards every attribute access to a per-thread parser."""

    __slots__ = ("_factory", "_tls", "_key", "_orig")

    def __init__(self, orig: Any, factory: Callable[[], Any], tls: threading.local, key: str):
        object.__setattr__(self, "_orig", orig)
        object.__setattr__(self, "_factory", factory)
        object.__setattr__(self, "_tls", tls)
        object.__setattr__(self, "_key", key)

    def _parser(self):
        parser = getattr(self._tls, self._key, None)
        if parser is None:
            parser = self._factory()
            setattr(self._tls, self._key, parser)
        return parser

    def __getattr__(self, name: str):
        return getattr(self._parser(), name)

    def __setattr__(self, name: str, value: Any):
        if name in _ThreadLocalParser.__slots__:
            object.__setattr__(self, name, value)
        else:
            setattr(self._parser(), name, value)

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<ThreadLocalParser for {type(self._orig).__name__}>"


def _clone_factory(orig):
    """Build a factory that returns a fresh, independent parser instance."""

    parser_cls = type(orig)
    semantics = getattr(orig, "_semantics", None)
    semantics_cls = type(semantics) if semantics is not None else None
    parseinfo = bool(getattr(getattr(orig, "config", None), "parseinfo", True))

    def factory():
        if semantics_cls is None:
            return parser_cls()
        return parser_cls(semantics=semantics_cls(), parseinfo=parseinfo)

    return factory


def _patch_tatsu(tls: threading.local) -> int:
    import importlib

    patched = 0
    for module_path, attr in _TATSU_TARGETS:
        try:
            module = importlib.import_module(module_path)
        except Exception:  # pragma: no cover - optional sub-modules
            continue
        orig = getattr(module, attr, None)
        if orig is None or isinstance(orig, _ThreadLocalParser):
            continue
        setattr(
            module,
            attr,
            _ThreadLocalParser(orig, _clone_factory(orig), tls, f"{module_path}.{attr}"),
        )
        patched += 1
    return patched


def _patch_fast_downward() -> bool:
    """Serialize + memoize ``fast_downward.pddl2sas``."""

    try:
        import fast_downward
    except Exception:  # pragma: no cover
        return False

    orig = getattr(fast_downward, "pddl2sas", None)
    if orig is None or getattr(orig, "_alfworld_patched", False):
        return False

    lock = threading.Lock()
    cache: "OrderedDict[Any, Any]" = OrderedDict()

    def pddl2sas(domain: str, problem: str, verbose: bool = False, optimize: bool = False):
        key = (domain, problem, bool(optimize))
        with lock:
            hit = cache.get(key)
            if hit is not None:
                cache.move_to_end(key)
                return hit
            # the translation itself is not re-entrant -> keep it under the lock
            result = orig(domain, problem, verbose=verbose, optimize=optimize)
            cache[key] = result
            while len(cache) > _PDDL_CACHE_SIZE:
                cache.popitem(last=False)
            return result

    pddl2sas._alfworld_patched = True
    fast_downward.pddl2sas = pddl2sas
    return True


def _patch_textgen_parse_cache() -> bool:
    """Memoize ``textworld.envs.pddl.textgen._parse_and_convert``.

    The function parses a grammar template (e.g. ``"go to sidetable 1"`` or
    ``"#GotoLocation.feedback#"``) into symbols.  The parse only depends on the
    string, but the resulting symbols are mutated afterwards (their context is
    overwritten), so a deep copy is returned from the cache.
    """

    try:
        from textworld.envs.pddl import textgen
    except Exception:  # pragma: no cover
        return False

    orig = getattr(textgen, "_parse_and_convert", None)
    if orig is None or getattr(orig, "_alfworld_patched", False):
        return False

    lock = threading.Lock()
    cache: "OrderedDict[Any, Any]" = OrderedDict()

    def _parse_and_convert(*args, **kwargs):
        key = (args, tuple(sorted(kwargs.items())))
        with lock:
            hit = cache.get(key)
            if hit is not None:
                cache.move_to_end(key)
                return copy.deepcopy(hit)
        result = orig(*args, **kwargs)
        with lock:
            cache[key] = copy.deepcopy(result)
            while len(cache) > _PARSE_CACHE_SIZE:
                cache.popitem(last=False)
        return result

    _parse_and_convert._alfworld_patched = True
    textgen._parse_and_convert = _parse_and_convert
    return True


def _patch_copy_context() -> bool:
    """Avoid the deep copy of the derivation context.

    ``copy_context`` deep copies ``variables`` and ``mapping``.  Those are
    only ever *read* while a grammar rule is expanded (the PDDL state itself
    is already shared by reference), so a shallow copy is enough and ~5x
    cheaper.
    """

    try:
        from textworld.envs.pddl import textgen
    except Exception:  # pragma: no cover
        return False

    if getattr(textgen, "copy_context", None) is None:
        return False
    if getattr(textgen.copy_context, "_alfworld_patched", False):
        return False

    def copy_context(context):
        return {
            "state": context["state"],
            "facts": context["facts"],
            "variables": dict(context["variables"]),
            "mapping": dict(context["mapping"]),
            "entity_infos": context["entity_infos"],
        }

    copy_context._alfworld_patched = True
    textgen.copy_context = copy_context
    return True


def apply() -> bool:
    """Apply all patches.  Returns ``True`` if this call did the work."""

    global _APPLIED
    if _APPLIED:
        return False

    tls = threading.local()
    n_patched = _patch_tatsu(tls)
    _patch_fast_downward()
    _patch_textgen_parse_cache()
    _patch_copy_context()

    _APPLIED = True
    if n_patched == 0:
        raise RuntimeError("patches.apply(): no TextWorld parser was patched")
    return True
