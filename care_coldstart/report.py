"""Builds the 'RAPOR A0 — VERİ' block exclusively from files in RESULTS_ROOT/00_audit."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


def _read_csv(p: Path) -> pd.DataFrame | None:
    return pd.read_csv(p, keep_default_na=False, dtype=str) if p.exists() else None


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col].replace("", pd.NA), errors="coerce")


def _gb(n) -> str:
    return "n/a" if n is None else f"{n} bayt ({n / 1e9:.2f} GB)"


def _missing(p: Path) -> str:
    return f"(dosya yok: {p.name})"


def _section(md: str, name: str) -> str:
    m = re.search(rf"^## {re.escape(name)}\n(.*?)(?=^## |\Z)", md, flags=re.S | re.M)
    return m.group(1).strip() if m else ""


def build_report(audit: Path) -> str:
    L: list[str] = ["=" * 60, "RAPOR A0 — VERİ", "=" * 60, ""]

    L.append("1. Ortam")
    p = audit / "environment.json"
    if p.exists():
        e = json.loads(p.read_text(encoding="utf-8"))
        L += [f"   Python: {e['python']}", f"   GPU: {e['gpu']}",
              f"   Boş alan (/content, veri kökü): {_gb(e['free_bytes_data_root'])}",
              f"   Boş alan (Drive, önbellek): {_gb(e['free_bytes_drive_cache'])}"]
    else:
        L.append("   " + _missing(p))

    L += ["", "2. İndirme"]
    p = audit / "download_info.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        L += [f"   md5 beklenen: {d['md5_expected']}", f"   md5 bulunan:  {d['md5_found']}",
              f"   md5 eşleşti mi: {d['md5_match']}",
              f"   zip içi dosya sayısı: {d.get('zip_file_count', 'n/a')}",
              f"   zip toplam açılmış boyut: {_gb(d.get('zip_uncompressed_bytes'))}"]
    else:
        L.append("   " + _missing(p))
    p = audit / "storage.csv"
    st = _read_csv(p)
    if st is not None:
        for r in st.itertuples():
            L.append(f"   {r.kind} toplam boyut ({r.n_files} dosya): {_gb(int(r.total_bytes))}")
    else:
        L.append("   " + _missing(p))

    L += ["", "3. tree.txt (ilk 40 satır)"]
    p = audit / "tree.txt"
    L += ["   " + x for x in p.read_text(encoding="utf-8").splitlines()[:40]] if p.exists() else ["   " + _missing(p)]

    L += ["", "4. farms.csv"]
    p = audit / "farms.csv"
    farms = _read_csv(p)
    L += [farms.to_string(index=False)] if farms is not None else ["   " + _missing(p)]

    L += ["", "5. events.csv"]
    p = audit / "events.csv"
    ev = _read_csv(p)
    if ev is not None:
        L.append(f"   toplam satır: {len(ev)}")
        L.append(pd.crosstab(ev["farm"], ev["event_label"]).to_string())
    else:
        L.append("   " + _missing(p))

    L += ["", "6. datasets.csv"]
    p = audit / "datasets.csv"
    ds = _read_csv(p)
    if ds is not None:
        cols = sorted({c for c in ds["partition_column"] if c})
        vals = sorted({x.rsplit(":", 1)[0] for pc in ds["partition_counts"] for x in pc.split(";") if x})
        L.append(f"   eğitim/tahmin sütunu: {cols if cols else 'bulunamadı'}")
        L.append(f"   sütundaki değerler (kodlama): {vals if vals else 'yok'}")
        z = ds.assign(z=_num(ds, "longest_zero_run")).groupby("farm")["z"].max()
        L.append("   çiftlik başına en uzun sıfır dizisi (satır):")
        L += [f"     {k}: {int(v) if pd.notna(v) else 'n/a'}" for k, v in z.items()]
        dup = _num(ds, "duplicate_timestamps").sum()
        L.append(f"   yinelenen zaman damgası toplamı: {int(dup)}")
    else:
        L.append("   " + _missing(p))

    L += ["", "7. turbine_history.csv (gün)"]
    p = audit / "turbine_history.csv"
    th = _read_csv(p)
    if th is not None:
        for col in ("train_span_days", "train_rows_days", "train_before_event_start_days"):
            t = th.assign(v=_num(th, col)).groupby("farm")["v"].agg(["count", "min", "median", "max"])
            L.append(f"   {col}:")
            L.append("\n".join("     " + ln for ln in t.to_string().splitlines()))
    else:
        L.append("   " + _missing(p))

    L += ["", "8. readme_summary.md alıntıları"]
    p = audit / "readme_summary.md"
    if p.exists():
        md = p.read_text(encoding="utf-8")
        for name in ("status_type_id", "train_test_partition"):
            L += [f"   --- {name} ---", _section(md, name) or "   belgede yok"]
    else:
        L.append("   " + _missing(p))

    L += ["", "9. Belgede bulunamayan veya belirsiz kalan"]
    p = audit / "audit_notes.csv"
    notes = _read_csv(p)
    if notes is not None:
        L += [f"   - [{r.area}] {r.note}" for r in notes.itertuples()] or ["   (kayıt yok)"]
    else:
        L.append("   " + _missing(p))
    return "\n".join(L)
