from pathlib import Path
import json
import pandas as pd
import h5py

# Project dataset location
ROOT = Path(r"C:\Users\NITHISHVARAN T P\OneDrive\Pictures\Screenshots\filez\FINAL_YEAR_PROJ\Project\Digital_Twin\digital-twin-intelligent-monitoring\Dataset\FAIR_DC_MOTOR")
EXCEL = ROOT / "open_DC_motor-processing data.xlsx"

PHASE_FOLDERS = [
    "01-Start 3V",
    "02-Change 5V",
    "03-Re_start 3V",
    "04-Change 5V",
]

def safe_attr(value):
    """Convert HDF5 metadata values into printable Python values."""
    try:
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, bytes):
            return value.decode("latin-1", errors="replace")
        if isinstance(value, list):
            return [safe_attr(x) for x in value]
        return value
    except Exception as exc:
        return f"<could not decode: {exc}>"

def inspect_hdf5(path):
    result = {"file": path.name, "dataset_names": [], "datasets": [], "attributes": {}}
    try:
        with h5py.File(path, "r") as h5:
            def visitor(name, obj):
                if isinstance(obj, h5py.Dataset):
                    result["dataset_names"].append(name)
                    result["datasets"].append({
                        "name": name,
                        "shape": list(obj.shape),
                        "dtype": str(obj.dtype),
                    })
                    try:
                        result["attributes"][name] = {
                            str(k): safe_attr(obj.attrs.get(k))
                            for k in obj.attrs.keys()
                        }
                    except Exception as exc:
                        result["attributes"][name] = {"attribute_read_error": str(exc)}
            h5.visititems(visitor)
            try:
                result["root_attributes"] = {
                    str(k): safe_attr(h5.attrs.get(k)) for k in h5.attrs.keys()
                }
            except Exception as exc:
                result["root_attributes"] = {"attribute_read_error": str(exc)}
    except Exception as exc:
        result["error"] = str(exc)
    return result

def main():
    if not ROOT.exists():
        raise FileNotFoundError(f"Dataset folder not found: {ROOT}")
    if not EXCEL.exists():
        raise FileNotFoundError(f"Excel file not found: {EXCEL}")

    df = pd.read_excel(EXCEL)
    if "File" not in df.columns:
        raise ValueError("Expected a 'File' column in the Excel workbook.")

    excel_names = set(df["File"].dropna().astype(str).map(lambda x: Path(x).name))
    all_hdf5 = {}
    phase_rows = []

    for folder_name in PHASE_FOLDERS:
        folder = ROOT / folder_name
        files = sorted(folder.glob("*.hdf5")) if folder.exists() else []
        for file_path in files:
            all_hdf5[file_path.name] = str(file_path)
            phase_rows.append({"phase_folder": folder_name, "file": file_path.name})

    hdf5_names = set(all_hdf5)
    excel_only = sorted(excel_names - hdf5_names)
    hdf5_only = sorted(hdf5_names - excel_names)

    # Match Excel records to their folder using the exact filename.
    phase_map = {row["file"]: row["phase_folder"] for row in phase_rows}
    df["matched_phase_folder"] = df["File"].astype(str).map(
        lambda x: phase_map.get(Path(x).name, "UNMATCHED")
    )

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    phase_stats = df[df["matched_phase_folder"] != "UNMATCHED"].groupby(
        "matched_phase_folder"
    )[numeric_cols].agg(["count", "mean", "std", "min", "max"])

    # Inspect one example file from each phase, not all raw samples.
    examples = {}
    for folder_name in PHASE_FOLDERS:
        folder_files = sorted((ROOT / folder_name).glob("*.hdf5"))
        if folder_files:
            examples[folder_name] = inspect_hdf5(folder_files[0])

    report = {
        "excel_file": str(EXCEL),
        "excel_shape": list(df.shape),
        "excel_columns": df.columns.tolist(),
        "excel_duplicate_filenames": int(df["File"].duplicated().sum()),
        "excel_missing_cells": int(df.isna().sum().sum()),
        "excel_unique_filenames": int(df["File"].nunique()),
        "hdf5_total": len(hdf5_names),
        "phase_folder_counts": {
            folder: sum(1 for row in phase_rows if row["phase_folder"] == folder)
            for folder in PHASE_FOLDERS
        },
        "excel_rows_matched_to_hdf5": int(df["matched_phase_folder"].ne("UNMATCHED").sum()),
        "excel_rows_unmatched": len(excel_only),
        "hdf5_files_unmatched": len(hdf5_only),
        "excel_only_filenames": excel_only,
        "hdf5_only_filenames": hdf5_only,
        "sample_hdf5_inspection": examples,
    }

    output = ROOT / "dataset_inspection_report"
    output.mkdir(exist_ok=True)
    (output / "dataset_inspection_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8"
    )
    pd.DataFrame({"excel_only_filename": excel_only}).to_csv(
        output / "excel_only_files.csv", index=False
    )
    pd.DataFrame({"hdf5_only_filename": hdf5_only}).to_csv(
        output / "hdf5_only_files.csv", index=False
    )
    df.to_csv(output / "excel_with_phase_mapping.csv", index=False)
    phase_stats.to_csv(output / "phase_wise_numeric_statistics.csv")

    print("\n=== F.A.I.R. DATASET INSPECTION ===")
    print(f"Excel rows/columns: {df.shape}")
    print(f"Unique Excel filenames: {df['File'].nunique()}")
    print(f"Total HDF5 files in four folders: {len(hdf5_names)}")
    print("\nHDF5 files per folder:")
    for folder, count in report["phase_folder_counts"].items():
        print(f"  {folder}: {count}")
    print(f"\nExcel rows matched to HDF5: {report['excel_rows_matched_to_hdf5']}")
    print(f"Excel filenames without HDF5: {len(excel_only)}")
    print(f"HDF5 filenames absent from Excel: {len(hdf5_only)}")
    print(f"\nReports saved in: {output}")
    print("Open dataset_inspection_summary.json for HDF5 structures and metadata.")

if __name__ == "__main__":
    main()
