"""JSON Schemas for the kit formats."""
import json
import os

_DIR = os.path.dirname(os.path.abspath(__file__))

#: Format name -> schema file.
SCHEMAS = {
    "zuspec.kit": "kit.v1.json",
    "zuspec.shell-map": "shell-map.v1.json",
}


def schema(fmt: str) -> dict:
    """The JSON Schema of file format *fmt*."""
    with open(os.path.join(_DIR, SCHEMAS[fmt])) as f:
        return json.load(f)
