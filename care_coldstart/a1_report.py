"""Print the A1 data report exclusively from hygiene and baseline result files."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, dtype=str) if path.exists() else pd.DataFrame()


def _file_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else f"(dosya yok: {path.name})"


def build_report(results_root: Path) -> str:
    hygiene = results_root / "01_hygiene"
    baseline = results_root / "02_baselines"
    lines = ["=" * 60, "RAPOR A1 — VERİ", "=" * 60, ""]

    constants = _read(hygiene / "constant_columns.csv")
    lines.append("1. Çiftlik başına tüm veri kümelerinde sabit sütun sayısı.")
    if constants.empty:
        lines.append("(dosya yok veya boş)")
    else:
        rows = constants[constants["dataset"].eq("__ALL_DATASETS__")]
        lines.append(rows[["farm", "constant_count", "constant_columns"]].to_string(index=False)
                     if len(rows) else "Çiftlik-geneli sabit sütun kaydı yok.")

    zeros = _read(hygiene / "zero_runs.csv")
    lines.append("\n2. Sabit sütunlar çıkarıldıktan sonra çiftlik başına en uzun sıfır dizisi (gün) ve sütunu.")
    if len(zeros):
        zeros["longest_zero_run_days"] = pd.to_numeric(zeros["longest_zero_run_days"], errors="coerce")
        best = zeros.loc[zeros.groupby("farm")["longest_zero_run_days"].idxmax()]
        lines.append(best[["farm", "dataset", "longest_zero_run_days", "longest_zero_run_column"]].to_string(index=False))
    else:
        lines.append("(dosya yok veya boş)")

    lines.append("\n3. event_conflicts.csv tamamı.")
    lines.append(_file_text(hygiene / "event_conflicts.csv"))

    contamination = _read(hygiene / "train_contamination.csv")
    lines.append("\n4. train_contamination.")
    if len(contamination):
        contamination["contaminating_event_count"] = pd.to_numeric(
            contamination["contaminating_event_count"], errors="coerce"
        ).fillna(0)
        contaminated = contamination[contamination["contaminating_event_count"] > 0]
        lines.append(f"Kirli veri kümesi sayısı: {len(contaminated)}")
        lines.append(contaminated.to_string(index=False))
    else:
        lines.append("(dosya yok veya boş)")

    lines.append("\n5. summary.csv.")
    lines.append(_file_text(baseline / "summary.csv"))

    lines.append("\n6. comparison_to_paper.csv tamamı.")
    lines.append(_file_text(baseline / "comparison_to_paper.csv"))

    diagnostics = _read(baseline / "isolation_forest_diagnostics.csv")
    lines.append("\n7. Isolation forest çalışma süresi ve PCA bileşen sayısı.")
    if len(diagnostics):
        for farm, group in diagnostics.groupby("farm"):
            lines.append(
                f"{farm}: süre toplam={pd.to_numeric(group['runtime_seconds']).sum():.6g} sn; "
                f"PCA min/medyan/maks={pd.to_numeric(group['pca_components']).min():.0f}/"
                f"{pd.to_numeric(group['pca_components']).median():.0f}/"
                f"{pd.to_numeric(group['pca_components']).max():.0f}"
            )
    else:
        lines.append("(dosya yok veya boş)")
    lines.append("\n8. CAREScore parametreleri.")
    lines.append(_file_text(baseline / "care_score_parameters.csv"))
    return "\n".join(lines)
