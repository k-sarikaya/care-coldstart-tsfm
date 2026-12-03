# care-coldstart-tsfm

Early fault detection on wind turbines from SCADA data, targeting turbines with
no history ("cold start"): pre-trained time-series foundation models are
evaluated as normal-behaviour models.

Data: "CARE to Compare" v6, Zenodo record 15846963
(DOI 10.5281/zenodo.15846963), file `CARE_To_Compare.zip`, licence CC BY-SA 4.0.

Step A0 (this state of the repository) only downloads, converts and audits the
data. No model is trained and no anomaly method is implemented.

Step A1 adds data-hygiene checks, the official CARE score adapter, and control
baselines. It does not add a foundation model or the cold-start protocol.

Step A2 adds the cold-start protocol (`configs/protocol.yaml`): for each dataset
and each history window it defines the target-turbine history, a turbine-disjoint
source pool from the other turbines of the same farm, and the evaluation set, and
verifies every split with leakage checks. A turbine's dataset files whose sensor
values disagree with the turbine's majority version stay out of the source pool
(`source_pool.version_rule`, `care_coldstart/versions.py`) but are still evaluated
as targets. No model is trained in A2.

Step A3-pilot (`configs/pilot.yaml`, `care_coldstart/pilot.py`) is a small go/no-go test on one
farm: Chronos-2 used as an in-context normal-behaviour model (frozen context of source-turbine days
plus the target's clean history) against a gradient-boosting NBM and an Isolation Forest that see
exactly the same rows. Alarm thresholds are calibrated on source-turbine days disjoint from the
context, the official CARE score is computed with the vendored scorer, and a pre-registered
decision (`gate.margin`) is written to `results/04_pilot/decision.json`.

## Layout

- `care_coldstart/` – package (config, download, conversion, audit, report)
- `scripts/` – command-line entry points
- `configs/` – `paths.yaml` (locations) and `dataset.yaml` (source and layout assumptions)
- `notebooks/00_colab_setup.ipynb` – Colab driver for step A0
- `notebooks/01_hygiene_baselines.ipynb` – CPU Colab driver for step A1
- `notebooks/02_coldstart_protocol.ipynb` – CPU Colab driver for step A2
- `notebooks/03_pilot.ipynb` – GPU Colab driver for the A3 pilot (`requirements-pilot.txt` adds chronos-forecasting)
- `results/` – small CSV/MD outputs copied from a run
- `tests/` – pytest suite using a synthetic CARE-like structure

## Paths

All scripts read `configs/paths.yaml`. Any key can be overridden with an
environment variable `CARE_<KEY>`: `CARE_DATA_ROOT`, `CARE_ZIP_LOCAL_PATH`,
`CARE_ZIP_DRIVE_PATH`, `CARE_CACHE_ROOT`, `CARE_RESULTS_ROOT`
(`CARE_PATHS_YAML`, `CARE_DATASET_YAML` and `CARE_PROTOCOL_YAML` select
alternative config files).

## Running on Colab

1. Open `notebooks/00_colab_setup.ipynb` in Colab (GitHub tab or upload).
2. Run all cells. The notebook mounts Google Drive, clones or updates this
   repository, installs `requirements.txt`, then runs, in order:
   `scripts/download_data.py --keep-zip-on-drive`, `scripts/convert_to_parquet.py`,
   `scripts/00_data_audit.py`, `scripts/print_report_a0.py`.
3. The zip is stored on Drive, the extracted data lives on Colab's temporary
   disk, the Parquet cache and audit outputs are written to Drive.

## Running A1 on Colab

Use `notebooks/01_hygiene_baselines.ipynb` after the A0 cache exists. It runs
the hygiene checks, control baselines and A1 report on CPU. All transformations
used by the isolation-forest baseline are learned separately from each
dataset's training rows.

## Running A2 on Colab

Use `notebooks/02_coldstart_protocol.ipynb` after A1. It runs
`scripts/03_coldstart_protocol.py` (exits with status 1 if any leakage check
fails) and `scripts/print_report_a2.py`. The splits use metadata columns only;
a separate diagnostic compares copies of the same turbine and timestamp across
dataset files (status, partition, and an evenly spaced subset of sensor columns).

The protocol, per dataset and history window `k` (`history_windows`):

- target history: training rows of the target dataset in
  `[first prediction timestamp - gap - k, first prediction timestamp - gap)`;
  `full` uses the whole training partition (turbine-specific reference);
- source pool: training rows of the other turbines of the same farm, strictly
  before the target's first prediction timestamp, de-duplicated over datasets
  that share a turbine;
- in both, rows inside any anomaly event of the row's own turbine (widened by
  the configured margins) and rows with a non-normal status are removed; the
  same turbine and timestamp can occur in several dataset files, and a row is
  kept only if its status is normal in every copy;
- evaluation set: the full prediction partition of the target dataset.

## Running the A3 pilot on Colab

Use `notebooks/03_pilot.ipynb` on a GPU runtime after A2. It runs a one-dataset smoke test
(`scripts/04_pilot.py --datasets 0 --histories 0D 7D`) and then the full pilot. Outputs are in
`results/04_pilot/` (`summary.csv`, `events.csv`, `checks.csv`, `selection.csv`, `report_pilot.md`,
`decision.json`). The run stops with status 1 if any leakage check fails. For the `full` window the
Chronos context is capped to the most recent `context.max_context_steps` rows, while the baselines use
the whole history.

## Tests

```
pip install -r requirements-dev.txt
pytest
```
