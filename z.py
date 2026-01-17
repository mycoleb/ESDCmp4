#!/usr/bin/env python3
"""
Extract any ZIP files found in a directory, even if they have .csv extensions.

It detects ZIPs by magic bytes (PK), not by filename.
Extracts contents into: <outdir>/<stem_of_original_file>/

Usage:
  python extract_zips.py --in data/raw --out data/extracted
"""

import argparse
import zipfile
from pathlib import Path


def is_zip_by_magic(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(2) == b"PK"
    except Exception:
        return False


def safe_stem(path: Path) -> str:
    # keeps folders readable even for "1_3_Dataset.csv"
    return path.name.replace(".", "_")


def extract_one(zip_path: Path, out_base: Path) -> tuple[bool, str]:
    """
    Returns (did_extract, message)
    """
    if not is_zip_by_magic(zip_path):
        return (False, "not a zip")

    target_dir = out_base / safe_stem(zip_path)
    target_dir.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            # Basic safety: avoid zip-slip paths like ../../evil
            for member in zf.infolist():
                member_name = member.filename

                # Skip directories
                if member_name.endswith("/"):
                    continue

                # Resolve destination and ensure it stays inside target_dir
                dest = (target_dir / member_name).resolve()
                if not str(dest).startswith(str(target_dir.resolve())):
                    continue

                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, open(dest, "wb") as dst:
                    dst.write(src.read())

        return (True, f"extracted to {target_dir}")
    except zipfile.BadZipFile:
        return (False, "bad zip file")
    except Exception as e:
        return (False, f"error: {e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="indir", default="data/raw", help="Input directory")
    ap.add_argument("--out", dest="outdir", default="data/extracted", help="Output directory")
    args = ap.parse_args()

    indir = Path(args.indir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    files = sorted([p for p in indir.iterdir() if p.is_file()])
    if not files:
        print(f"No files found in {indir}")
        return 1

    extracted = 0
    for p in files:
        did, msg = extract_one(p, outdir)
        if did:
            extracted += 1
            print(f"[ZIP] {p.name} -> {msg}")
        else:
            # Print only if it *looks* like it might be compressed but isn't ZIP
            # Otherwise it's just a normal CSV and we skip noise.
            pass

    print(f"\nDone. ZIPs extracted: {extracted}")
    print(f"Output folder: {outdir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
