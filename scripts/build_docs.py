"""Write the docs that are generated from the code, so they cannot drift from it.

    python scripts/build_docs.py            write docs/SCENARIOS.md and docs/CATALOG.md
    python scripts/build_docs.py --check    exit 1 if either is out of date (the tests do the same)

``docs/SCENARIOS.md`` is the scenario guide (``robotsim guide``). ``docs/CATALOG.md``
lists every object type, material, tool head and goal with its settings (``robotsim catalog``).
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def pages() -> dict:
    from robotsim.guide import GUIDE, catalog_page
    return {"docs/SCENARIOS.md": GUIDE.strip() + "\n", "docs/CATALOG.md": catalog_page().strip() + "\n"}


def main(argv=None) -> int:
    check = "--check" in (argv if argv is not None else sys.argv[1:])
    stale = []
    for name, text in pages().items():
        path = os.path.join(ROOT, name)
        current = None
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                current = fh.read()
        if current == text:
            continue
        stale.append(name)
        if not check:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
            print(f"wrote {name}")
    if check and stale:
        print("out of date: " + ", ".join(stale) + ". Run: python scripts/build_docs.py", file=sys.stderr)
        return 1
    if not stale:
        print("docs are up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
