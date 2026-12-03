"""Text report of the A3-pilot results (Turkish headings, like the other step reports)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .pilot import BASELINES, decide

TABLES = ("summary", "events", "scores", "splits", "checks", "selection")


def load_tables(out_dir: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for name in TABLES:
        path = Path(out_dir) / f"{name}.csv"
        out[name] = pd.read_csv(path, dtype={"dataset": str}) if path.exists() and path.stat().st_size else pd.DataFrame()
    return out


def _fmt(frame: pd.DataFrame) -> str:
    return frame.to_string(index=False, float_format=lambda v: f"{v:.4f}") if len(frame) else "(yok)"


def build_report(tables: dict[str, pd.DataFrame], pilot: dict) -> str:
    summary, events = tables["summary"], tables["events"]
    lines = ["=" * 60, "RAPOR A3-PİLOT — Chronos-2 bağlam-içi NBM, soğuk başlangıç", "=" * 60, ""]
    if summary.empty:
        return "\n".join(lines + ["(sonuç yok)"])
    lines.append(f"Çiftlik: {pilot['farm']}   Pencereler: {', '.join(map(str, pilot['histories']))}   "
                 f"Birincil varyant: {pilot['scoring']['primary_variant']}")
    sel = tables["selection"]
    if len(sel):
        lines.append("\n1. Seçilen sensörler.")
        lines.append(_fmt(sel[["role", "sensor_name", "description", "column"]]))
    checks = tables["checks"]
    if len(checks):
        lines.append(f"\n2. Sızıntı kontrolleri: {int(checks['all_pass'].sum())}/{len(checks)} bölme geçti.")
    splits = tables["splits"]
    if len(splits):
        lines.append("\n3. Bölme boyutları (medyan).")
        lines.append(_fmt(splits.groupby("history")[["n_history", "n_context_source_rows", "n_calibration_rows",
                                                     "n_eval_rows"]].median().reset_index()))
        fallback = int(splits["history_fallback_0d"].sum()) if "history_fallback_0d" in splits else 0
        lines.append(f"Geçmişi boş kalan (0 gün'e düşen) bölme: {fallback}")
    lines.append("\n4. CARE (birincil varyant) — yöntem × pencere × alfa.")
    cols = [c for c in ("method", "history", "alpha", "CARE", "coverage", "accuracy", "earliness", "reliability",
                        "case_auc", "row_auc_median") if c in summary.columns]
    lines.append(_fmt(summary[cols].sort_values(["history", "alpha", "method"])))
    lines.append("\n5. Ön-kayıtlı karar.")
    for window in ("7D", "0D"):
        if window not in set(summary["history"].astype(str)):
            continue
        d = decide(summary, events, pilot, window)
        lines.append(json.dumps(d, indent=None, ensure_ascii=False, default=float))
    if len(events):
        alpha = float(pilot["scoring"]["alphas"][0])
        ev = events[np.isclose(events["alpha"].astype(float), alpha)]
        wide = ev.pivot_table(index=["dataset", "event_label"], columns=["history", "method"], values="event_score")
        lines.append(f"\n6. Veri kümesi başına olay skoru (alfa={alpha}); anomalide weighted_score, normalde accuracy.")
        lines.append(wide.round(3).reset_index().to_string(index=False))
    lines.append("\nNot: 'full' pencerede Chronos bağlamı en son max_context_steps satırla sınırlıdır; tabanlar tüm geçmişi görür.")
    return "\n".join(lines)
