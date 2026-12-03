"""Print the A2 data report exclusively from 03_protocol result files."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .protocol import EVAL_CHECKS, HISTORY_CHECKS, SOURCE_CHECKS


def _read(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, dtype={"dataset": str, "dataset_a": str, "dataset_b": str, "history": str},
                       keep_default_na=False)


def _num(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def _bool(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame[column].astype(str).str.lower().eq("true")


def build_report(results_root: Path) -> str:
    d = results_root / "03_protocol"
    lines = ["=" * 60, "RAPOR A2 — VERİ", "=" * 60, ""]

    config = d / "protocol_config.yaml"
    lines.append("1. Protokol yapılandırması (protocol_config.yaml).")
    lines.append(config.read_text(encoding="utf-8") if config.exists() else "(dosya yok)")

    datasets = _read(d / "dataset_checks.csv")
    lines.append("2. Veri kümesi düzeyi kontroller.")
    if len(datasets):
        lines.append(f"Veri kümesi sayısı: {len(datasets)}")
        for column in ("single_asset", "train_before_prediction"):
            lines.append(f"{column} = False olan: {int((~_bool(datasets, column)).sum())}")
        for column in ("nat_timestamps", "unknown_partition_rows"):
            lines.append(f"{column} toplamı: {int(_num(datasets, column).sum())}")
        lines.append("interval_seconds değerleri: " + ", ".join(
            f"{v:g} ({n})" for v, n in _num(datasets, "interval_seconds").value_counts().sort_index().items()))
        anomalies = datasets[datasets["event_label"].eq("anomaly")].copy()
        anomalies["lead"] = _num(anomalies, "event_start_minus_prediction_start_days")
        lines.append("Anomaly olaylarında event_start − prediction_start (gün), çiftlik başına min/medyan/maks:")
        for farm, group in anomalies.groupby("farm"):
            lines.append(f"  {farm}: {group['lead'].min():.3f} / {group['lead'].median():.3f} / {group['lead'].max():.3f}")
        before = anomalies[anomalies["lead"] < 0]
        lines.append(f"Olayı tahmin penceresinden önce başlayan anomaly veri kümesi: {len(before)}")
        if len(before):
            lines.append(before[["farm", "dataset", "event_start", "prediction_start", "lead",
                                 "n_train_rows_in_own_event"]].to_string(index=False))
        overlapping = datasets[datasets["overlapping_event_ids"].ne("")]
        lines.append(f"Aynı türbinde olay penceresi kesişen veri kümesi: {len(overlapping)}")
        if len(overlapping):
            lines.append(overlapping[["farm", "dataset", "asset", "event_label",
                                      "overlapping_event_ids", "overlapping_event_labels"]].to_string(index=False))
    else:
        lines.append("(dosya yok veya boş)")

    copies = _read(d / "status_copies.csv")
    lines.append("\n2b. Aynı türbin ve zaman damgasının birden çok veri kümesindeki kopyaları (status).")
    lines.append(copies.to_string(index=False) if len(copies) else "(dosya yok veya boş)")
    lines.append("Kural: bir satır ancak bütün kopyalarında normal status taşıyorsa eğitimde kullanılır.")

    pairs = _read(d / "duplicate_pairs.csv")
    lines.append("\n2c. Aynı türbinin veri kümesi çiftleri: ortak zaman damgalarında status ve sensör değeri uyumu.")
    if len(pairs):
        for column in ("n_shared_timestamps", "n_status_differ", "n_cells_compared", "n_cells_differ",
                       "n_cells_nan_vs_value", "n_rows_sensor_differ", "n_rows_status_and_sensor_differ"):
            pairs[column] = _num(pairs, column)
        pairs["max_abs_diff"] = _num(pairs, "max_abs_diff")
        summary = pairs.groupby("farm").agg(
            n_pairs=("dataset_a", "size"),
            n_pairs_overlapping=("n_shared_timestamps", lambda s: int((s > 0).sum())),
            shared_timestamps=("n_shared_timestamps", "sum"),
            status_differ=("n_status_differ", "sum"),
            columns_compared=("n_columns_compared", lambda s: pd.to_numeric(s, errors="coerce").max()),
            cells_compared=("n_cells_compared", "sum"),
            cells_differ=("n_cells_differ", "sum"),
            cells_nan_vs_value=("n_cells_nan_vs_value", "sum"),
            rows_sensor_differ=("n_rows_sensor_differ", "sum"),
            rows_status_and_sensor_differ=("n_rows_status_and_sensor_differ", "sum"),
            max_abs_diff=("max_abs_diff", "max"),
        ).reset_index()
        lines.append(summary.to_string(index=False))
        differ = pairs[(pairs["n_status_differ"] > 0) | (pairs["n_cells_differ"] > 0)]
        lines.append(f"Uyuşmazlık içeren çiftler ({len(differ)}):")
        if len(differ):
            lines.append(differ[["farm", "asset", "dataset_a", "dataset_b", "n_shared_timestamps",
                                 "n_status_differ", "n_rows_sensor_differ", "max_abs_diff",
                                 "partition_pairs"]].to_string(index=False))
    else:
        lines.append("(dosya yok veya boş)")
    statuses = _read(d / "duplicate_status_pairs.csv")
    lines.append("\n2d. Uyuşmayan status çiftleri (çiftlik toplamı).")
    if len(statuses):
        statuses["n_rows"] = _num(statuses, "n_rows")
        lines.append(statuses.groupby(["farm", "status_a", "status_b"])["n_rows"].sum()
                     .reset_index().sort_values(["farm", "n_rows"], ascending=[True, False]).to_string(index=False))
    else:
        lines.append("(yok)")

    versions = _read(d / "file_versions.csv")
    lines.append("\n2e. Türbin başına çoğunluk sensör sürümü (kaynak havuzuna girecek dosyalar).")
    if len(versions):
        versions["version_size"] = _num(versions, "version_size")
        by_role = versions.groupby(["farm", "role"]).size().unstack(fill_value=0).reset_index()
        lines.append(by_role.to_string(index=False))
        odd = versions[versions["role"].ne("majority")]
        lines.append(f"Havuz dışında bırakılan dosya: {len(odd)} (hedef olarak yine değerlendirilir).")
        if len(odd):
            lines.append(odd[["farm", "asset", "dataset", "role", "version_size", "n_versions"]].to_string(index=False))
    else:
        lines.append("(dosya yok veya boş)")

    consistency = _read(d / "consistency_with_hygiene.csv")
    lines.append("\n3. A1 ile tutarlılık (diğer anomaly olaylarına düşen train satırları, iki bağımsız kod yolu).")
    if len(consistency):
        mismatch = consistency[~_bool(consistency, "match")]
        lines.append(f"Karşılaştırılan veri kümesi: {len(consistency)}; uyuşmayan: {len(mismatch)}")
        if len(mismatch):
            lines.append(mismatch.to_string(index=False))
    else:
        lines.append("(karşılaştırma yapılmadı: dosya yok ya da dışlama marjları sıfır değil)")

    checks = _read(d / "leakage_checks.csv")
    lines.append("\n4. Sızıntı kontrolleri (her satır bir hedef × geçmiş penceresi).")
    if len(checks):
        lines.append(f"Bölme sayısı: {len(checks)}; all_pass = False: {int((~_bool(checks, 'all_pass')).sum())}")
        for name in HISTORY_CHECKS + SOURCE_CHECKS + EVAL_CHECKS:
            lines.append(f"  {name}: başarısız {int((~_bool(checks, name)).sum())}")
    else:
        lines.append("(dosya yok veya boş)")

    splits = _read(d / "splits.csv")
    lines.append("\n5. Hedef geçmişi: çiftlik × pencere başına temiz satır sayısı (min/medyan/maks) ve kısa pencere sayısı.")
    if len(splits):
        splits["n_history_num"] = _num(splits, "n_history")
        splits["short"] = _bool(splits, "history_short")
        order = list(dict.fromkeys(splits["history"]))
        rows = []
        for (farm, history), g in splits.groupby(["farm", "history"], sort=False):
            rows.append({
                "farm": farm, "history": history, "n_targets": len(g),
                "nominal": int(_num(g, "n_history_nominal").median()),
                "min": int(g["n_history_num"].min()), "median": float(g["n_history_num"].median()),
                "max": int(g["n_history_num"].max()),
                "excl_other_events_total": int(_num(g, "n_excluded_other_events").sum()),
                "excl_own_event_total": int(_num(g, "n_excluded_own_event").sum()),
                "excl_status_total": int(_num(g, "n_excluded_status").sum()),
                "excl_other_copy_total": int(_num(g, "n_excluded_status_other_copy").sum()),
                "short": int(g["short"].sum()),
                "zero_rows": int(g["n_history_num"].eq(0).sum()),
            })
        table = pd.DataFrame(rows)
        table["history"] = pd.Categorical(table["history"], categories=order, ordered=True)
        lines.append(table.sort_values(["farm", "history"]).to_string(index=False))
        short = splits[splits["short"]]
        lines.append(f"\nKısa pencereli bölmeler ({len(short)}):")
        if len(short):
            lines.append(short[["farm", "dataset", "history", "n_history_nominal", "n_history",
                                "n_excluded_other_events", "n_excluded_own_event", "n_excluded_status",
                                "n_excluded_status_other_copy"]].to_string(index=False))
    else:
        lines.append("(dosya yok veya boş)")

    lines.append("\n6. Kaynak havuzu (hedef başına; geçmiş penceresinden bağımsız).")
    pools = _read(d / "pool_stats.csv")
    if len(pools):
        lines.append(pools.to_string(index=False))
    if len(splits):
        per_target = splits.drop_duplicates(["farm", "dataset"])
        for farm, g in per_target.groupby("farm"):
            rows_ = _num(g, "n_source_rows")
            assets = _num(g, "n_source_assets")
            lines.append(f"{farm}: kaynak satır min/medyan/maks = {rows_.min():.0f}/{rows_.median():.0f}/{rows_.max():.0f}; "
                         f"kaynak türbin min/medyan/maks = {assets.min():.0f}/{assets.median():.0f}/{assets.max():.0f}; "
                         f"kaynaksız hedef = {int(rows_.eq(0).sum())}")

    groups = _read(d / "turbine_groups.csv")
    lines.append("\n7. Türbin grupları (türbin-ayrık bölme ve kümeli bootstrap birimi).")
    lines.append(groups.to_string(index=False) if len(groups) else "(dosya yok veya boş)")
    return "\n".join(lines)
