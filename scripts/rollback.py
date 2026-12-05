"""Roll back the canary: set canary_weight to 0 in config/service.yaml (the service hot-reloads it)."""

import re
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "config" / "service.yaml"
text = path.read_text()
new, n = re.subn(r"(?m)^(\s*canary_weight:\s*)[0-9.]+.*$", r"\g<1>0.0    # rolled back", text)
if not n:
    raise SystemExit("canary_weight not found in config/service.yaml")
path.write_text(new)
print("canary_weight set to 0.0; all new sessions go to the stable prompt.")
