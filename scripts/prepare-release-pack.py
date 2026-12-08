#!/usr/bin/env python3
"""Stage a local model pack for publishing (maintainers only; standard library only).

NOT needed to build or run film-dust. It:

1. copies `dust-model.json` and the model file it names from SOURCE into DEST (a new
   or empty folder);
2. checks the model's size and SHA-256 against the manifest before copying anything;
3. removes local absolute paths from the manifest's free-form `training` record: any
   string that is an absolute path becomes its last component, and the count of
   replacements is printed;
4. writes `SHA256SUMS` (sha256sum format) for the staged files.

The staged manifest's own SHA-256, which `film-dust` records as `manifest_sha256`, then
differs from the local pack's. The model's SHA-256 does not change.

Usage: python3 scripts/prepare-release-pack.py SOURCE_PACK DEST_DIR
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

MANIFEST = "dust-model.json"
# A POSIX absolute path, a home-relative path, or a Windows drive or UNC path.
ABSOLUTE = re.compile(r"^(/|~/|[A-Za-z]:[\\/]|\\\\)")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def scrub(value, replaced: list[str]):
    """`value` with every absolute path string reduced to its last component."""
    if isinstance(value, dict):
        return {k: scrub(v, replaced) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v, replaced) for v in value]
    if isinstance(value, str) and ABSOLUTE.match(value):
        replaced.append(value)
        name = re.split(r"[\\/]", value.rstrip("/\\"))[-1]
        return name or "."
    return value


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    source, dest = Path(argv[1]), Path(argv[2])
    manifest = json.loads((source / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("format") != "rawmakase-film-dust-pack" or manifest.get("format_version") != 1:
        sys.exit(f"{source / MANIFEST} is not a rawmakase-film-dust-pack v1 manifest")
    model = manifest["model"]
    name = model["file"]
    if Path(name).name != name or name in ("", ".", ".."):
        sys.exit(f"the model file {name!r} is not a bare file name")
    model_path = source / name
    size, digest = model_path.stat().st_size, sha256(model_path)
    if size != model["size_bytes"] or digest != model["sha256"]:
        sys.exit(f"{model_path} is {size} bytes, SHA-256 {digest}: not what the manifest pins")

    replaced: list[str] = []
    if "training" in manifest:
        manifest["training"] = scrub(manifest["training"], replaced)
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    leftover = [s for s in re.findall(r'"([^"]*)"', text) if ABSOLUTE.match(s)]
    leftover += [m for m in ("/home/", "/Users/", "/mnt/", "/root/", ":\\\\Users") if m in text]
    if leftover:
        sys.exit(f"local paths remain in the manifest: {leftover[:3]}")

    if dest.exists() and any(dest.iterdir()):
        sys.exit(f"{dest} is not empty")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model_path, dest / name)
    if sha256(dest / name) != model["sha256"]:
        sys.exit("the copied model does not match its SHA-256")
    (dest / MANIFEST).write_text(text, encoding="utf-8")

    sums = [f"{sha256(dest / f)}  {f}" for f in sorted([MANIFEST, name])]
    (dest / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"staged {dest}: {len(replaced)} local path(s) removed from the training record")
    print(f"manifest_sha256 {sha256(dest / MANIFEST)}")
    print(f"model_sha256    {model['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
