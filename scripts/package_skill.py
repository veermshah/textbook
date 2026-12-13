"""Packages skill/textbook-tutor into docs/public/downloads/textbook-tutor.zip (deterministic output)."""
import pathlib
import zipfile

root = pathlib.Path(__file__).resolve().parent.parent
src = root / "skill" / "textbook-tutor"
out = root / "docs" / "public" / "downloads" / "textbook-tutor.zip"
out.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(src.rglob("*")):
        if f.is_file():
            info = zipfile.ZipInfo(f"textbook-tutor/{f.relative_to(src)}", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, f.read_bytes())
print("wrote", out.relative_to(root), out.stat().st_size, "bytes")
