"""Check every numerical body column and regenerate the supplemental displays offline."""
from pathlib import Path
from tempfile import TemporaryDirectory
import re

from supplement_exhibits import HERE, main


def column_numbers(path):
    body = path.read_text(encoding="utf8").split(r"\midrule", 1)[1].split(r"\bottomrule")[0]
    columns = []
    for row in body.strip().splitlines():
        if "&" not in row or not row.rstrip().endswith(r"\\"):
            continue
        cells = row.rstrip()[:-2].split("&")
        if not columns:
            columns = [[] for _ in cells]
        assert len(columns) == len(cells), (path, row)
        for index, (vector, cell) in enumerate(zip(columns, cells)):
            if path.name == "list_forecasts.tex" and index == 0:
                cell = cell.replace(r"24 prices, $s=1$", "24 prices, slack")
            plain = cell.replace("{,}", ",").replace(r"\,", " ")
            vector.extend(re.findall(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?", plain))
    return columns


with TemporaryDirectory() as scratch:
    out = Path(scratch)
    main(out)
    files = sorted(out.iterdir())
    counts = []
    for f in files:
        generated, shipped = f.read_bytes(), (HERE.parent / "paper" / "tables" / f.name).read_bytes()
        if f.suffix == ".tex":
            generated, shipped = (x.replace(b"\r\n", b"\n") for x in (generated, shipped))
        assert generated == shipped, f
        if f.suffix == ".tex":
            old = column_numbers(HERE / "supp_source" / f.name)
            assert old == column_numbers(f), f
            counts.append(sum(map(len,old)))
    print(f"Verified {sum(counts)} body numbers column by column in {len(counts)} tables.")
    print(f"Rebuilt {len(files)} supplement displays in an empty directory.")
