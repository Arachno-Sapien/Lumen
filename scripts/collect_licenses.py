"""Copy the license files of every installed Python package into one folder.

    uv run --no-dev python scripts/collect_licenses.py OUT_DIR

Run this when building an installer or any bundle that contains the packages, and ship OUT_DIR
with it. Packages without a license file are listed, so their text can be added by hand.
"""
import importlib.metadata
import re
import shutil
import sys
from pathlib import Path

WANTED = re.compile(r"(licen[cs]e|copying|notice)", re.I)


def main(out: Path) -> int:
    missing = []
    for dist in sorted(importlib.metadata.distributions(), key=lambda d: d.metadata["Name"].lower()):
        name = f"{dist.metadata['Name']}-{dist.version}"
        # Only the package's own metadata folder: source trees hold unrelated files with similar names.
        files = [f for f in dist.files or [] if ".dist-info" in f.parts[0] and WANTED.search(str(Path(*f.parts[1:])))]
        for f in files:
            dest = out / name / "_".join(f.parts[1:])
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dist.locate_file(f), dest)
        if not files:
            missing.append(name)
    print(f"copied to {out}\nno license file, add by hand: {', '.join(missing) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])) if len(sys.argv) == 2 else __doc__)
