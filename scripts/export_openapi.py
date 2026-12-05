"""Write the OpenAPI spec for the frontend team: python scripts/export_openapi.py"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.api.main import app  # noqa: E402

out = ROOT / "docs" / "api" / "openapi.json"
out.write_text(json.dumps(app.openapi(), indent=2) + "\n")
print(f"wrote {out.relative_to(ROOT)}")
