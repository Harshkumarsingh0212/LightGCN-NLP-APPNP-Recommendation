"""Flatten every .ipynb under original_notebooks/ into a readable .py dump
(code cells only, plus any stdout that was saved with the notebook)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent / "original_notebooks"
OUT = ROOT / "_dumps"
OUT.mkdir(exist_ok=True)

include_outputs = "--with-outputs" in sys.argv

for nb_path in sorted(ROOT.rglob("*.ipynb")):
    if "_dumps" in nb_path.parts:
        continue
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"SKIP {nb_path.name}: {e}")
        continue

    lines = []
    for n, cell in enumerate(nb.get("cells", [])):
        src = "".join(cell.get("source", [])).rstrip()
        if not src:
            continue
        kind = cell.get("cell_type")
        lines.append(f"\n# {'=' * 70}\n# CELL {n} [{kind}]\n# {'=' * 70}")
        if kind == "markdown":
            lines.extend(f"# {l}" for l in src.splitlines())
        else:
            lines.append(src)
            if include_outputs:
                texts = []
                for o in cell.get("outputs", []):
                    if "text" in o:
                        texts.append("".join(o["text"]))
                    elif "data" in o and "text/plain" in o["data"]:
                        texts.append("".join(o["data"]["text/plain"]))
                if texts:
                    body = "".join(texts).strip()
                    tail = body.splitlines()[-40:]
                    lines.append("\n# --- OUTPUT (last 40 lines) ---")
                    lines.extend(f"# {l}" for l in tail)

    dest = OUT / f"{nb_path.parent.name}__{nb_path.stem}.py"
    dest.write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(nb.get('cells', [])):3d} cells -> {dest.name}")
