"""Library descriptions (``zuspec.techlib`` YAML): what a target characterizes.

One YAML per library: its flow (the :mod:`.targets` entry that measures it),
its corners, and the flow's settings (schema: ``schemas/techlib.json``).
A spec is a path to a YAML file or a name. A name resolves, first hit wins:
a built-in (``techlibs/<name>.yaml`` beside this module), ``<name>.yaml`` in a
directory of ``$ZSP_TECHLIB_PATH`` (os.pathsep list), then the techlibs of
entry-point group ``zuspec.synth.techlibs``. A name can't shadow a built-in;
give a path to load a file of the same name.

String values expand ``${VAR}``: ``TECHLIB_DIR`` (the YAML's directory),
``IVPM_PACKAGES`` (from the environment, else the nearest ``packages/`` that
ivpm made, looking up from the YAML's directory and then the working
directory), or any environment variable. ``{speed}``-style fields are the
flow's templates and stay as they are.
"""
import json
import os
import re

import yaml

BUILTIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "techlibs")
SCHEMA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schemas", "techlib.json")

ENV_PATH = "ZSP_TECHLIB_PATH"
EP_GROUP = "zuspec.synth.techlibs"

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def builtin_names():
    return sorted(f[:-5] for f in os.listdir(BUILTIN_DIR) if f.endswith(".yaml"))


def _dir_libs(d):
    if not os.path.isdir(d):
        return {}
    return {f[:-5]: os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".yaml")}


def _ep_libs():
    """(entry point, {name: path}) for each entry point in :data:`EP_GROUP`.
    An entry point loads a directory, a ``{name: path}`` mapping, or a
    callable returning either."""
    from importlib import metadata
    out = []
    for ep in metadata.entry_points(group=EP_GROUP):
        v = ep.load()
        if callable(v):
            v = v()
        if isinstance(v, dict):
            out.append((ep.name, {str(k): os.fspath(p) for k, p in v.items()}))
        else:
            out.append((ep.name, _dir_libs(os.fspath(v))))
    return out


def _sources():
    """(source, {name: path}) in resolution order after the built-ins."""
    env = [(f"{ENV_PATH}:{d}", _dir_libs(d))
           for d in os.environ.get(ENV_PATH, "").split(os.pathsep) if d]
    return env + [(f"entry point {n}", m) for n, m in _ep_libs()]


def find(spec):
    """The YAML file of techlib ``spec`` (see the module docstring)."""
    builtin = os.path.join(BUILTIN_DIR, f"{spec}.yaml")
    if os.sep not in spec and os.path.isfile(builtin):
        return builtin
    if os.path.isfile(spec):
        return spec
    if os.sep not in spec:
        for _, libs in _sources():
            if spec in libs:
                return libs[spec]
    raise ValueError(f"no techlib {spec!r}: not a built-in ({', '.join(builtin_names())}), "
                     f"not a file, and not in ${ENV_PATH} or entry-point group {EP_GROUP}")


def names():
    """(name, source) of every techlib :func:`load` finds by name, in
    resolution order; a name shadowed by an earlier source is left out."""
    out = [(n, "built-in") for n in builtin_names()]
    seen = {n for n, _ in out}
    for src, libs in _sources():
        for n in libs:
            if n not in seen:
                seen.add(n)
                out.append((n, src))
    return out


def ivpm_packages(start=None):
    """``$IVPM_PACKAGES``, else the nearest ``packages/`` dir ivpm made
    (holding ``packages.envrc`` or ``ivpm.json``) at or above ``start`` or
    the working directory; None when there is none."""
    if os.environ.get("IVPM_PACKAGES"):
        return os.environ["IVPM_PACKAGES"]
    for top in [start, os.getcwd()]:
        d = os.path.abspath(top) if top else None
        while d:
            p = os.path.join(d, "packages")
            if any(os.path.isfile(os.path.join(p, f)) for f in ("packages.envrc", "ivpm.json")):
                return p
            up = os.path.dirname(d)
            d = None if up == d else up
    return None


def expand(value, variables, where="techlib"):
    """``value`` with ``${VAR}`` replaced in every string, recursively.
    ``variables`` maps a name to a value or to a callable giving it (None:
    unknown); the environment is the fallback."""
    if isinstance(value, dict):
        return {k: expand(v, variables, where) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v, variables, where) for v in value]
    if not isinstance(value, str):
        return value

    def sub(m):
        n = m.group(1)
        v = variables.get(n)
        v = v() if callable(v) else v
        if v is None:
            v = os.environ.get(n)
        if v is None:
            raise ValueError(f"{where}: ${{{n}}} is not set")
        return v
    return _VAR.sub(sub, value)


def _validate(lib, path):
    if not isinstance(lib, dict) or lib.get("format") != "zuspec.techlib" \
            or lib.get("version") != 1:
        raise ValueError(f"{path}: not a zuspec.techlib version 1 file")
    try:
        import jsonschema
    except ImportError:
        for key in ("name", "flow", "corners"):
            if key not in lib:
                raise ValueError(f"{path}: missing {key!r}")
        return
    with open(SCHEMA) as fp:
        schema = json.load(fp)
    err = jsonschema.exceptions.best_match(jsonschema.Draft202012Validator(schema)
                                           .iter_errors(lib))
    if err is not None:
        at = "/".join(str(p) for p in err.absolute_path) or "(top)"
        raise ValueError(f"{path}: {at}: {err.message}")


def load(spec):
    """The techlib dict for ``spec`` (a YAML path or a name), validated and
    with ``${VAR}`` expanded. ``_path`` is the file it came from."""
    path = os.path.abspath(find(spec))
    with open(path) as fp:
        lib = yaml.safe_load(fp)
    _validate(lib, path)
    d = os.path.dirname(path)
    lib = expand(lib, {"TECHLIB_DIR": d, "IVPM_PACKAGES": lambda: ivpm_packages(d)}, path)
    lib["_path"] = path
    return lib


def path(lib, p):
    """File ``p`` of ``lib``: absolute as is, else under ``pdk_root`` when
    the library has one, else beside the YAML."""
    if os.path.isabs(p):
        return p
    return os.path.join(lib.get("pdk_root") or os.path.dirname(lib["_path"]), p)


def is_builtin(lib):
    """True when ``lib`` is one of the techlibs shipped with zuspec-synth."""
    path = lib.get("_path")
    return bool(path) and os.path.dirname(path) == os.path.abspath(BUILTIN_DIR)


def corner(lib, name=None):
    """The corner ``name`` (default: the library's default) with its name and model name."""
    name = name or lib.get("default_corner") or next(iter(lib["corners"]))
    if name not in lib["corners"]:
        raise ValueError(f"{lib['name']}: no corner {name!r} "
                         f"(corners: {', '.join(lib['corners'])})")
    c = dict(lib["corners"][name] or {})
    c["name"] = name
    c.setdefault("model", f"{lib['name']}-{name}")
    return c
