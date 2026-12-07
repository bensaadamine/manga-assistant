"""Add column titles to an existing grid PNG, no regeneration.

    python scripts/label_grid.py outputs/bungo/compare_loras.png Outline "B3 (no LoRA)" "B4 (LoRA)"

Writes <name>_labeled.png next to the input.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image

from manga.utils import add_headers


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    src = Path(sys.argv[1])
    out = src.with_name(src.stem + "_labeled.png")
    add_headers(Image.open(src).convert("RGB"), sys.argv[2:]).save(out)
    print("saved ->", out)


if __name__ == "__main__":
    main()
