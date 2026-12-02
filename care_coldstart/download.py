"""Download, verification, inspection and extraction of the dataset zip."""
from __future__ import annotations

import csv
import hashlib
import os
import re
import shutil
import time
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

CHUNK = 1 << 20


class DownloadError(RuntimeError):
    pass


def md5_file(path: Path, desc: str = "md5") -> str:
    h = hashlib.md5()
    size = path.stat().st_size
    with open(path, "rb") as fh, tqdm(total=size, unit="B", unit_scale=True, desc=desc) as bar:
        while True:
            block = fh.read(CHUNK * 8)
            if not block:
                break
            h.update(block)
            bar.update(len(block))
    return h.hexdigest()


def _total_from_response(resp: requests.Response, start: int) -> int | None:
    cr = resp.headers.get("Content-Range")
    if cr:
        m = re.match(r"bytes (\d+)-(\d+)/(\d+|\*)", cr)
        if m and m.group(3) != "*":
            return int(m.group(3))
    cl = resp.headers.get("Content-Length")
    return int(cl) + start if cl is not None else None


def download_with_resume(url: str, dest: Path, max_retries: int = 8, timeout: tuple = (30, 120),
                         backoff: float = 2.0) -> Path:
    """Stream url to dest. Resumes from dest.part via HTTP Range; restarts from scratch
    whenever the server does not honour the range request."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    total = None
    for attempt in range(1, max_retries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                if resp.status_code == 416:
                    m = re.match(r"bytes \*/(\d+)", resp.headers.get("Content-Range", ""))
                    if m and int(m.group(1)) == have:
                        total = have
                        break
                    part.unlink(missing_ok=True)
                    continue
                resp.raise_for_status()
                if have and resp.status_code == 206:
                    cr = re.match(r"bytes (\d+)-", resp.headers.get("Content-Range", ""))
                    if not cr or int(cr.group(1)) != have:
                        part.unlink(missing_ok=True)
                        continue
                    mode, start = "ab", have
                else:
                    mode, start = "wb", 0  # fresh download, or server ignored Range
                total = _total_from_response(resp, start)
                with open(part, mode) as fh, tqdm(total=total, initial=start, unit="B",
                                                  unit_scale=True, desc="download") as bar:
                    for block in resp.iter_content(CHUNK):
                        if block:
                            fh.write(block)
                            bar.update(len(block))
            size = part.stat().st_size
            if total is not None and size != total:
                raise requests.ConnectionError(f"incomplete download: {size} of {total} bytes")
            break
        except (requests.RequestException, OSError) as exc:
            if attempt == max_retries:
                raise DownloadError(f"download failed after {max_retries} attempts: {exc}") from exc
            print(f"[download] attempt {attempt} failed ({exc}); retrying")
            time.sleep(backoff * attempt)
    else:
        raise DownloadError("download did not complete")
    os.replace(part, dest)
    return dest


def copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def zip_manifest(zip_path: Path, out_csv: Path) -> tuple[int, int]:
    """Write per-entry sizes; return (file count, total uncompressed bytes)."""
    n_files, total = 0, 0
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf, open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "is_dir", "file_size", "compress_size"])
        for info in zf.infolist():
            is_dir = info.is_dir()
            w.writerow([info.filename, int(is_dir), info.file_size, info.compress_size])
            if not is_dir:
                n_files += 1
                total += info.file_size
    return n_files, total


def extract_zip(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.infolist()
        for info in tqdm(members, desc="extract", unit="file"):
            zf.extract(info, dest)  # zipfile strips absolute paths and '..' components


def write_tree(root: Path, out_txt: Path, levels: int = 2, exclude: set[str] | None = None) -> list[str]:
    """First `levels` directory levels under root, one entry per line."""
    exclude = exclude or set()
    lines = [f"{root.name}/"]

    def walk(d: Path, depth: int):
        for p in sorted(d.iterdir(), key=lambda q: (not q.is_dir(), q.name)):
            if p.name in exclude or p.name.startswith(".extracted_"):
                continue
            lines.append("  " * depth + p.name + ("/" if p.is_dir() else ""))
            if p.is_dir() and depth < levels:
                walk(p, depth + 1)

    walk(root, 1)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines
