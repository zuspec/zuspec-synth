"""Entry points for zuspec-synth: each returns a directory to search by name."""
import os

_HERE = os.path.dirname(os.path.abspath(__file__))


def techlibs():
    """Directory of ``<name>.yaml`` library descriptions."""
    return os.path.join(_HERE, "techlibs")


def models():
    """Directory of ``<name>.json`` delay models (``zsp-charact run -o`` here)."""
    return os.path.join(_HERE, "models")
