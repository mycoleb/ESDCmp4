#!/usr/bin/env python3
"""
Analyze CSV and ZIP files in data/raw directory to understand their structure.
Handles ZIP files, various encodings, and wide-format tables.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
import json
import zipfile
from io import BytesIO


def is_zip_file(filepath: Path) -> bool:
    """Check if file is a ZIP file by reading magic bytes."""
    try:
        with open(filepath, 'rb') as f:
            return f.read(2) == b'PK'
    except:
        return False


def extract_csv_from_zip(filepath: Path) -> Tuple[bytes, str]:
    """
    Extract CSV data from ZIP file.
    Returns (csv_bytes, csv_filename).
    """
    with zipfile.ZipFile(filepath, 'r') as zf:
        csv_files = [n for n in zf.namelist() if n.lower().endswith('.csv')]
        
        if not csv_files:
            raise ValueError(f"No CSV files found in ZIP")
        
        # Pick the largest CSV file
        largest = max(csv_files, key=lambda n: zf.getinfo(n).file_size)
        csv_bytes = zf.read(largest)
        
        return csv_bytes, largest


def read_csv_robust(data: bytes, filepath_name: str, nrows: int = None) -> Tuple[pd.DataFrame, str]:
    """
    Try to read CSV with multiple encodings and separators.
    Returns (DataFrame, encoding_used) or raises exception.
    """
    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin-1", "iso-8859-1", "windows-1252"]
    
    # Normalize line endings first - convert \r\r\n to \n
    # This fixes issues with StatCan CSV files
    data_normalized = data.replace(b'\r\r\n', b'\n').replace(b'\r\n', b'\n').replace(b'\r', b'\n')
    
    # Auto-detect separator from first line if possible
    first_line = data_normalized.split(b'\n')[0][:200]
    
    # Count potential separators in first line
    separators_to_try = []
    if b',' in first_line:
        separators_to_try.append(',')
    if b'|' in first_line:
        separators_to_try.append('|')
    if b'\t' in first_line:
        separators_to_try.append('\t')
    if b';' in first_line:
        separators_to_try.append(';')
    
    # If none found, try all including auto-detect
    if not separators_to_try:
        separators_to_try = [',', '\t', ';', '|', None]
    else:
        # Add None for auto-detect as backup
        separators_to_try.append(None)
    
    best_df = None
    best_encoding = None
    best_score = -1
    errors_encountered = []
    
    for encoding in encodings:
        for sep in separators_to_try:
            try:
                df = pd.read_csv(
                    BytesIO(data_normalized),
                    encoding=encoding,
                    sep=sep,
                    engine="python",
                    on_bad_lines="skip",
                    nrows=nrows,
                    low_memory=False,
                    skipinitialspace=True
                )
                
                # Score based on: rows, columns, and ratio of non-null values
                if len(df) > 0 and len(df.columns) > 0:
                    # Check if we have too many unnamed columns (sign of wrong separator)
                    unnamed_ratio = sum(1 for c in df.columns if "unnamed" in str(c).lower()) / len(df.columns)
                    
                    # Check if first column name looks reasonable (not a number or single char)
                    first_col_name = str(df.columns[0])
                    has_good_header = len(first_col_name) > 1 and not first_col_name.isdigit()
                    
                    if unnamed_ratio < 0.5 and has_good_header:
                        # Score: favor more columns and rows
                        score = len(df) * len(df.columns) * (1 - unnamed_ratio)
                        
                        if score > best_score:
                            best_score = score
                            best_df = df.copy()
                            best_encoding = f"{encoding} (sep={repr(sep)})"
                            
            except Exception as e:
                errors_encountered.append(f"{encoding}/{sep}: {str(e)[:50]}")
                continue
    
    if best_df is not None:
        return best_df, best_encoding
    
    # If we couldn't parse, show some diagnostic info
    raise ValueError(f"Could not parse CSV. Tried {len(encodings) * len(separators_to_try)} combinations. Sample errors: {errors_encountered[:3]}")


def detect_wide_format(df: pd.DataFrame) -> bool:
    """
    Detect if this is a wide-format table where:
    - First row(s) might be multi-level headers
    - First column might be an index/period
    - Data values are spread across many columns
    """
    if len(df) == 0 or len(df.columns) == 0:
        return False
    
    # Check if first column contains mostly numeric values
    first_col = df.iloc[:, 0]
    try:
        numeric_vals = pd.to_numeric(first_col, errors="coerce")
        numeric_ratio = numeric_vals.notna().sum() / len(first_col)
        
        # Check if column headers contain "Table", "Period", or are mostly unnamed
        table_headers = sum(1 for c in df.columns if "table" in str(c).lower() or "period" in str(c).lower())
        unnamed_headers = sum(1 for c in df.columns if "unnamed" in str(c).lower())
        
        # Wide format if:
        # - First column is mostly numeric (period/index column)
        # - Many unnamed columns or table-related headers
        # - More than 5 columns
        is_wide = (numeric_ratio > 0.5 or table_headers > 2 or unnamed_headers > 3) and len(df.columns) > 5
        
        return is_wide
    except Exception:
        return False


def analyze_csv_structure(filepath: Path, max_preview_rows: int = 5) -> Dict:
    """
    Analyze a single CSV or ZIP file and return structural information.
    """
    result = {
        "filename": filepath.name,
        "filepath": str(filepath),
        "file_size_mb": filepath.stat().st_size / (1024 * 1024),
        "is_zip": False,
        "zip_inner_file": None,
        "error": None,
        "encoding_used": None,
        "shape": None,
        "is_wide_format": None,
        "column_count": None,
        "row_count": None,
        "columns": [],
        "first_rows_preview": None,
        "first_column_preview": None,
        "data_types": {},
        "null_percentages": {},
    }
    
    try:
        # Check if this is a ZIP file
        is_zip = is_zip_file(filepath)
        result["is_zip"] = is_zip
        
        if is_zip:
            # Extract CSV from ZIP
            csv_bytes, csv_filename = extract_csv_from_zip(filepath)
            result["zip_inner_file"] = csv_filename
            data_to_parse = csv_bytes
        else:
            # Read raw file
            data_to_parse = filepath.read_bytes()
        
        # Determine sample size based on file size
        nrows = None
        actual_row_count = None
        
        if result["file_size_mb"] > 100:
            nrows = 5000
            result["note"] = "Very large file - analyzed first 5000 rows only"
        elif result["file_size_mb"] > 50:
            nrows = 10000
            result["note"] = "Large file - analyzed first 10000 rows only"
        
        # Try to read the CSV with robust encoding detection
        df, encoding = read_csv_robust(data_to_parse, filepath.name, nrows=nrows)
        result["encoding_used"] = encoding
        
        result["shape"] = df.shape
        result["row_count"] = len(df)
        result["column_count"] = len(df.columns)
        result["is_wide_format"] = detect_wide_format(df)
        
        # Get column names (limit to first 20 for readability)
        result["columns"] = [str(c) for c in df.columns[:20]]
        if len(df.columns) > 20:
            result["columns"].append(f"... and {len(df.columns) - 20} more columns")
        
        # Get data types for first 10 columns
        result["data_types"] = {str(col): str(dtype) for col, dtype in list(df.dtypes.items())[:10]}
        
        # Calculate null percentages for first 10 columns
        for col in df.columns[:10]:
            null_pct = (df[col].isnull().sum() / len(df)) * 100
            result["null_percentages"][str(col)] = round(null_pct, 2)
        
        # Preview first few rows (showing first 5 columns)
        preview_df = df.head(max_preview_rows).iloc[:, :min(5, len(df.columns))]
        result["first_rows_preview"] = preview_df.to_dict(orient="records")
        
        # Preview first column (first 10 values)
        if len(df.columns) > 0:
            first_col_vals = df.iloc[:min(10, len(df)), 0].tolist()
            result["first_column_preview"] = [str(v)[:50] for v in first_col_vals]  # Limit string length
        
    except Exception as e:
        result["error"] = str(e)
    
    return result


def analyze_directory(data_dir: Path, output_json: Path = None) -> List[Dict]:
    """
    Analyze all CSV files in the directory.
    """
    # Look for both .csv files and potential ZIP files
    csv_files = sorted(
    p for p in data_dir.rglob("*")
    if p.is_file() and p.suffix.lower() in {".csv", ".tsv", ".txt"}
)

    
    if not csv_files:
        print(f"No CSV files found in {data_dir}")
        return []
    
    print(f"Found {len(csv_files)} CSV files in {data_dir}")
    print("=" * 80)
    
    results = []
    
    for i, csv_file in enumerate(csv_files, 1):
        print(f"\n[{i}/{len(csv_files)}] Analyzing: {csv_file.name}")
        print("-" * 80)
        
        analysis = analyze_csv_structure(csv_file)
        results.append(analysis)
        
        if analysis["error"]:
            print(f"  ✗ ERROR: {analysis['error']}")
            continue
        
        print(f"  File size: {analysis['file_size_mb']:.2f} MB")
        
        if analysis["is_zip"]:
            print(f"  Type: ZIP archive")
            print(f"  Inner CSV: {analysis['zip_inner_file']}")
        else:
            print(f"  Type: Direct CSV")
        
        print(f"  Encoding: {analysis['encoding_used']}")
        
        if "actual_row_count" in analysis and analysis["actual_row_count"]:
            print(f"  Shape: {analysis['row_count']:,} rows (sampled from {analysis['actual_row_count']:,} total) × {analysis['column_count']} columns")
        else:
            print(f"  Shape: {analysis['row_count']:,} rows × {analysis['column_count']} columns")
        
        print(f"  Wide format detected: {analysis['is_wide_format']}")
        
        if analysis.get("note"):
            print(f"  Note: {analysis['note']}")
        
        # Show column names
        print(f"\n  Column names (first {min(10, len(analysis['columns']))} of {analysis['column_count']}):")
        for col in analysis["columns"][:5]:
            print(f"    - {col}")
        if len(analysis["columns"]) > 5:
            remaining = len(analysis["columns"]) - 5
            print(f"    ... and {remaining} more")
        
        # Show first column preview
        if analysis["first_column_preview"]:
            print(f"\n  First column values (first {min(5, len(analysis['first_column_preview']))}):")
            for val in analysis["first_column_preview"][:5]:
                print(f"    {val}")
            if len(analysis["first_column_preview"]) > 5:
                print(f"    ...")
        
        # Show data types
        if analysis["data_types"]:
            print(f"\n  Data types (first 5 columns):")
            for col, dtype in list(analysis["data_types"].items())[:5]:
                null_pct = analysis["null_percentages"].get(col, 0)
                print(f"    {col}: {dtype} ({null_pct}% null)")
    
    # Save to JSON if requested
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_json.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\n{'=' * 80}")
        print(f"✓ Saved detailed analysis to: {output_json}")
    
    return results


def print_summary(results: List[Dict]):
    """
    Print a summary of all analyzed files.
    """
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    total_files = len(results)
    successful = sum(1 for r in results if not r["error"])
    failed = sum(1 for r in results if r["error"])
    zip_files = sum(1 for r in results if r.get("is_zip"))
    
    print(f"\nTotal files analyzed: {total_files}")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"  ZIP archives: {zip_files}")
    
    if successful > 0:
        total_rows = sum(r["row_count"] for r in results if r["row_count"])
        total_size = sum(r["file_size_mb"] for r in results)
        wide_format_count = sum(1 for r in results if r.get("is_wide_format"))
        
        print(f"\nTotal rows across all files: {total_rows:,}")
        print(f"Total size: {total_size:.2f} MB")
        print(f"Wide-format tables detected: {wide_format_count}/{successful}")
        
        # Group by dataset type
        print("\nFiles by dataset:")
        dataset_groups = {}
        for r in results:
            if not r["error"]:
                # Extract dataset number from filename (e.g., "1_1_" -> "Dataset 1")
                parts = r["filename"].split("_")
                if len(parts) >= 2 and parts[0].isdigit():
                    dataset_num = parts[0]
                    if dataset_num not in dataset_groups:
                        dataset_groups[dataset_num] = []
                    dataset_groups[dataset_num].append(r)
        
        for dataset_num in sorted(dataset_groups.keys(), key=int):
            files = dataset_groups[dataset_num]
            total_rows_ds = sum(f["row_count"] for f in files)
            print(f"  Dataset {dataset_num}: {len(files)} files, {total_rows_ds:,} total rows")
            for f in files:
                wide_indicator = " [WIDE]" if f.get("is_wide_format") else ""
                zip_indicator = " [ZIP]" if f.get("is_zip") else ""
                print(f"    - {f['filename']}: {f['row_count']:,} × {f['column_count']} cols{wide_indicator}{zip_indicator}")


def main():
    parser = argparse.ArgumentParser(description="Analyze CSV and ZIP files in data/raw directory")
    parser.add_argument("--dir", default="data/raw", help="Directory containing files")
    parser.add_argument("--output-json", help="Save detailed analysis to JSON file")
    parser.add_argument("--max-preview", type=int, default=5, help="Number of preview rows to show")
    
    args = parser.parse_args()
    
    data_dir = Path(args.dir)
    
    if not data_dir.exists():
        print(f"Error: Directory not found: {data_dir}")
        return 1
    
    output_json = Path(args.output_json) if args.output_json else None
    
    results = analyze_directory(data_dir, output_json)
    
    if results:
        print_summary(results)
        
        print("\n" + "=" * 80)
        print("RECOMMENDATIONS:")
        print("=" * 80)
        
        wide_files = [r for r in results if r.get("is_wide_format") and not r.get("error")]
        if wide_files:
            print(f"\n{len(wide_files)} wide-format tables detected. These may need reshaping:")
            for r in wide_files[:5]:
                print(f"  - {r['filename']}")
            if len(wide_files) > 5:
                print(f"  ... and {len(wide_files) - 5} more")
            print("\nConsider using --reshape-wide flag when processing these files.")
        
        large_files = [r for r in results if r.get("file_size_mb", 0) > 50 and not r.get("error")]
        if large_files:
            print(f"\n{len(large_files)} large files (>50MB) detected:")
            for r in large_files[:5]:
                print(f"  - {r['filename']}: {r['file_size_mb']:.2f} MB ({r['row_count']:,} rows)")
            print("\nConsider using --max-rows-per-resource when processing.")
    
    return 0


if __name__ == "__main__":
    exit(main())