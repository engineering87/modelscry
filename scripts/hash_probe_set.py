"""Compute and embed the content hash of a probe set file (spec 4.1)."""

import hashlib
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
doc = json.loads(path.read_text(encoding="utf-8"))
canonical = json.dumps(doc["probes"], sort_keys=True, separators=(",", ":"))
doc["content_hash"] = "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()
path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
print(doc["content_hash"])
