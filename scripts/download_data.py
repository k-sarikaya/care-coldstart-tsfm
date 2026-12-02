#!/usr/bin/env python
"""Download CARE_To_Compare.zip, verify md5, record a manifest and extract."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from care_coldstart.config import audit_dir, load_dataset_cfg, load_paths  # noqa: E402
from care_coldstart import download as dl  # noqa: E402


def nearest_existing(p: Path) -> Path:
    while not p.exists():
        p = p.parent
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keep-zip-on-drive", action="store_true",
                    help="store the zip at ZIP_DRIVE_PATH; reuse it if present and md5 matches")
    args = ap.parse_args(argv)

    paths = load_paths()
    cfg = load_dataset_cfg()
    expected = cfg["zenodo"]["md5"].lower()
    url = cfg["zenodo"]["url"]
    local, drive = paths["ZIP_LOCAL_PATH"], paths["ZIP_DRIVE_PATH"]
    out = audit_dir(paths)

    zip_used, downloaded, found = None, False, None

    if args.keep_zip_on_drive and drive.exists():
        found = dl.md5_file(drive, "md5 (drive zip)")
        if found == expected:
            print(f"[download] verified zip on Drive, skipping download: {drive}")
            zip_used = drive
        else:
            print(f"[download] Drive zip md5 mismatch ({found}); ignoring it")

    if zip_used is None and local.exists():
        found = dl.md5_file(local, "md5 (local zip)")
        if found == expected:
            print(f"[download] verified local zip, skipping download: {local}")
            zip_used = local
        else:
            print(f"[download] local zip md5 mismatch ({found}); removing and re-downloading")
            local.unlink()

    if zip_used is None:
        dl.download_with_resume(url, local)
        downloaded = True
        found = dl.md5_file(local, "md5 (downloaded)")
        zip_used = local

    info = {"url": url, "md5_expected": expected, "md5_found": found,
            "md5_match": found == expected, "zip_path": str(zip_used), "downloaded": downloaded}
    info_path = out / "download_info.json"
    if found != expected:
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"[download] MD5 MISMATCH expected={expected} found={found}. Not extracting.", file=sys.stderr)
        return 2

    if args.keep_zip_on_drive and zip_used != drive:
        print(f"[download] copying zip to Drive: {drive}")
        dl.copy_atomic(zip_used, drive)
        copied = dl.md5_file(drive, "md5 (drive copy)")
        if copied != expected:
            drive.unlink()
            info.update(md5_match=False, md5_found=copied)
            info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
            print("[download] Drive copy md5 mismatch; removed it. Not extracting.", file=sys.stderr)
            return 2

    n_files, total = dl.zip_manifest(zip_used, out / "zip_manifest.csv")
    info.update(zip_file_count=n_files, zip_uncompressed_bytes=total, extract_root=str(paths["DATA_ROOT"]))
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[download] zip contains {n_files} files, {total} bytes uncompressed")

    data_root = paths["DATA_ROOT"]
    marker = data_root / f".extracted_{expected}"
    if marker.exists():
        print(f"[download] already extracted under {data_root}")
    else:
        data_root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(nearest_existing(data_root)).free
        if free < total:
            print(f"[download] not enough free space for extraction: {free} < {total} bytes", file=sys.stderr)
            return 3
        dl.extract_zip(zip_used, data_root)
        marker.write_text(expected + "\n", encoding="utf-8")

    dl.write_tree(data_root, out / "tree.txt", levels=2, exclude={local.name})
    print(f"[download] wrote {out / 'tree.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
