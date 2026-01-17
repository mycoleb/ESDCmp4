import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests
from urllib.parse import urljoin

OPEN_CANADA_SITE = "https://open.canada.ca"
CKAN_BASE = "https://open.canada.ca/data/en/api/3/action"


def normalize_url(u: str) -> str:
    u = (u or "").strip()
    if not u:
        return u
    if u.startswith("/"):
        return urljoin(OPEN_CANADA_SITE, u)
    return u


def ckan_action(action: str, params: Dict) -> Dict:
    url = f"{CKAN_BASE}/{action}"
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    data = r.json()
    if not data.get("success"):
        raise RuntimeError(f"CKAN API error calling {action}: {data}")
    return data["result"]


def search_packages(query: str, rows: int = 10) -> List[Dict]:
    res = ckan_action("package_search", {"q": query, "rows": rows})
    return res.get("results", [])


def best_csv_resources(pkg: Dict) -> List[Dict]:
    out = []
    for r in pkg.get("resources", []):
        fmt = (r.get("format") or "").lower()
        url = (r.get("url") or "").lower()
        if "csv" in fmt or url.endswith(".csv") or url.endswith(".zip"):
            out.append(r)
    return out


def read_csv_robust(raw: bytes) -> pd.DataFrame:
    """
    Try multiple encodings + separators for StatCan/Government CSVs.
    Returns the DataFrame that parses most successfully.
    """
    from io import BytesIO

    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin-1", "iso-8859-1"]
    
    best_df = None
    best_score = -1
    
    for enc in encodings:
        for sep in [",", "\t", ";", "|"]:
            try:
                df = pd.read_csv(
                    BytesIO(raw),
                    encoding=enc,
                    sep=sep,
                    engine="python",
                    on_bad_lines="skip",
                    skip_blank_lines=True,
                )
                
                # Score based on shape and non-null values
                if len(df) > 0 and len(df.columns) > 0:
                    score = len(df) * len(df.columns) * (1 - df.isnull().sum().sum() / df.size)
                    if score > best_score:
                        best_score = score
                        best_df = df.copy()
            except Exception:
                continue
    
    if best_df is not None:
        return best_df
    
    # Final fallback
    try:
        return pd.read_csv(
            BytesIO(raw), 
            encoding="latin-1", 
            sep=None, 
            engine="python", 
            on_bad_lines="skip"
        )
    except Exception as e:
        raise ValueError(f"Could not parse CSV with any encoding/separator combination: {e}")


def download_resource_csv(url: str, save_raw: bool = False, raw_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Download CSV or ZIP(CSV) and parse robustly.
    Optionally save the raw bytes for inspection.
    """
    url = normalize_url(url)
    print(f"  Downloading: {url}")
    
    r = requests.get(url, timeout=180)
    r.raise_for_status()

    content_type = (r.headers.get("Content-Type") or "").lower()
    url_l = url.lower()

    # Save raw file if requested
    if save_raw and raw_path:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(r.content)
        print(f"  Saved raw download to: {raw_path}")

    if url_l.endswith(".zip") or "zip" in content_type:
        import zipfile
        from io import BytesIO

        zbuf = BytesIO(r.content)
        with zipfile.ZipFile(zbuf) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError(f"ZIP has no .csv files: {url}")

            # Pick largest CSV
            chosen = sorted(csv_names, key=lambda n: zf.getinfo(n).file_size, reverse=True)[0]
            raw = zf.read(chosen)
            print(f"  Extracted from ZIP: {chosen} ({len(raw):,} bytes)")

        df = read_csv_robust(raw)
        df["_zip_inner_file"] = chosen
        return df

    return read_csv_robust(r.content)


def detect_wide_format_cews(df: pd.DataFrame) -> bool:
    """
    Detect if this is a wide-format CEWS table where:
    - First row might be multi-table headers
    - Data values are spread across many columns
    """
    # Check if first column contains mostly numeric values
    first_col = df.iloc[:, 0]
    try:
        numeric_vals = pd.to_numeric(first_col, errors="coerce")
        numeric_ratio = numeric_vals.notna().sum() / len(first_col)
        
        # Check if column headers contain "Table" or "Period"
        table_headers = sum(1 for c in df.columns if "table" in str(c).lower() or "period" in str(c).lower())
        
        return numeric_ratio > 0.5 or table_headers > 3
    except Exception:
        return False


def reshape_wide_cews_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reshape a wide-format CEWS table into long format.
    
    Wide format example:
    Col0 (unnamed) | Table 1: Province... | Table 2: Industry... | Table 3: Size...
    0.01          | ...                  | ...                  | ...
    0.02          | ...                  | ...                  | ...
    
    We want:
    period | table_name | value
    1      | Province   | 0.01
    2      | Province   | 0.02
    """
    print("  Detected wide-format table, attempting reshape...")
    
    # Create period index from row numbers
    df_copy = df.copy()
    df_copy.insert(0, "period", range(1, len(df_copy) + 1))
    
    # Melt to long format
    id_vars = ["period"]
    
    # Try to identify which columns are actual data vs metadata
    value_cols = []
    for col in df_copy.columns:
        if col == "period":
            continue
        # Check if column has mostly numeric data
        try:
            numeric_ratio = pd.to_numeric(df_copy[col], errors="coerce").notna().sum() / len(df_copy)
            if numeric_ratio > 0.3:  # At least 30% numeric
                value_cols.append(col)
        except Exception:
            continue
    
    if not value_cols:
        print("  Warning: Could not identify value columns, using all columns")
        value_cols = [c for c in df_copy.columns if c != "period"]
    
    df_long = df_copy.melt(
        id_vars=id_vars,
        value_vars=value_cols,
        var_name="table_column",
        value_name="value"
    )
    
    # Convert values to numeric
    df_long["value"] = pd.to_numeric(df_long["value"], errors="coerce")
    df_long = df_long.dropna(subset=["value"])
    
    print(f"  Reshaped: {len(df)} rows × {len(value_cols)} cols → {len(df_long)} rows (long format)")
    
    return df_long


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", required=True, help="Search query for Open Canada datasets (CKAN)")
    ap.add_argument("--rows", type=int, default=5, help="How many datasets to inspect")
    ap.add_argument("--out", default="data/staging_from_ckan.csv", help="Output CSV to save")
    ap.add_argument("--save-raw", action="store_true", help="Save raw downloaded files for inspection")
    ap.add_argument("--reshape-wide", action="store_true", help="Attempt to reshape wide-format tables")
    args = ap.parse_args()

    pkgs = search_packages(args.q, rows=args.rows)
    if not pkgs:
        raise SystemExit(f"No datasets found for query: {args.q!r}")

    print(f"Found {len(pkgs)} datasets matching '{args.q}'")
    print("=" * 80)

    frames = []
    raw_dir = Path("data/raw") if args.save_raw else None

    for pkg_idx, pkg in enumerate(pkgs, 1):
        title = pkg.get("title") or pkg.get("name")
        pkg_id = pkg.get("id")
        csv_res = best_csv_resources(pkg)

        print(f"\n[{pkg_idx}/{len(pkgs)}] {title}")
        
        if not csv_res:
            print("  ⊗ No CSV/ZIP resources found")
            continue

        for res_idx, res0 in enumerate(csv_res, 1):
            res_url = normalize_url(res0.get("url"))
            res_name = res0.get("name") or res0.get("id")

            print(f"  Resource {res_idx}/{len(csv_res)}: {res_name}")

            # Prepare raw file path if saving
            raw_path = None
            if args.save_raw and raw_dir:
                safe_name = re.sub(r'[^\w\-.]', '_', res_name)[:100]
                raw_path = raw_dir / f"{pkg_idx}_{res_idx}_{safe_name}.csv"

            try:
                df = download_resource_csv(res_url, save_raw=args.save_raw, raw_path=raw_path)
            except Exception as e:
                print(f"  ✗ Failed to download/parse: {e}")
                continue

            # Clean column names
            df.columns = [str(c).strip() for c in df.columns]

            # Check if this is a wide-format CEWS table
            if args.reshape_wide and detect_wide_format_cews(df):
                try:
                    df = reshape_wide_cews_table(df)
                except Exception as e:
                    print(f"  Warning: Reshape failed, using original: {e}")

            # Add metadata
            df["_source_dataset_title"] = title
            df["_source_dataset_id"] = pkg_id
            df["_source_resource_name"] = res_name
            df["_source_resource_url"] = res_url

            frames.append(df)
            print(f"  ✓ Loaded: {len(df):,} rows × {len(df.columns)} cols")

    if not frames:
        raise SystemExit("Could not download any CSV resources from the matched datasets.")

    print("\n" + "=" * 80)
    out_df = pd.concat(frames, ignore_index=True, sort=False)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, encoding="utf-8")
    
    print(f"\n✓ Wrote staging file: {out_path.resolve()}")
    print(f"  Total rows: {len(out_df):,}")
    print(f"  Total columns: {len(out_df.columns)}")
    print("\nNext steps:")
    print("1. Inspect the staging CSV to understand the data structure")
    print("2. Create a custom mapper to extract period/year, program, spend, and outcomes")
    print("3. Run the animation script")


if __name__ == "__main__":
    main()