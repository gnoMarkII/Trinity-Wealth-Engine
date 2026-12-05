"""Export FastAPI OpenAPI schema to static JSON for TypeScript type generation."""
import json
import os
from pathlib import Path
import sys

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from api.main import app
from tools._atomic_io import _atomic_write_to


def main():
    schema = app.openapi()
    output_path = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "web", "openapi.json")))
    _atomic_write_to(output_path, json.dumps(schema, indent=2))
    print(f"Exported OpenAPI schema to {output_path} successfully ({len(schema.get('components', {}).get('schemas', {}))} schemas)")


if __name__ == "__main__":
    main()
