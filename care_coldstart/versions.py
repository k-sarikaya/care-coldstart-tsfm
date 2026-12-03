"""Which dataset files of a turbine carry the turbine's majority sensor version?

Several dataset files contain the same turbine over overlapping periods. For a few
turbines some file disagrees in its sensor values with the others (A2.2). Files that
share timestamps and whose compared sensor values are identical are put in one
version group. A turbine's majority version is its strictly largest group; the rest
are minority versions. If the largest groups tie, no file of that turbine is
trusted as a source-pool member ("tied").

Files that overlap no other file of their turbine cannot be judged and are not
listed; they stay usable. Only metadata and the A2 pair table are used.
"""
from __future__ import annotations

import pandas as pd

ROLES = ("majority", "minority", "tied")
EXCLUDED_ROLES = ("minority", "tied")


def _natural(value):
    s = str(value)
    return (0, int(s), s) if s.isdigit() else (1, 0, s)


def file_roles(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per judged dataset file: farm, asset, dataset, role, version_size, n_versions."""
    columns = ["farm", "asset", "dataset", "role", "version_size", "n_versions"]
    if pairs is None or pairs.empty:
        return pd.DataFrame(columns=columns)
    frame = pairs.copy()
    for column in ("n_shared_timestamps", "n_rows_sensor_differ"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame[frame["n_shared_timestamps"].fillna(0) > 0]
    rows = []
    for (farm, asset), group in frame.groupby(["farm", "asset"], sort=True):
        members = sorted(set(group["dataset_a"].astype(str)) | set(group["dataset_b"].astype(str)), key=_natural)
        parent = {m: m for m in members}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for row in group.itertuples():
            if row.n_rows_sensor_differ == 0:
                parent[find(str(row.dataset_a))] = find(str(row.dataset_b))
        components: dict[str, list[str]] = {}
        for m in members:
            components.setdefault(find(m), []).append(m)
        sizes = [len(c) for c in components.values()]
        top = max(sizes)
        n_top = sizes.count(top)
        for component in components.values():
            if len(components) == 1 or (n_top == 1 and len(component) == top):
                role = "majority"
            elif n_top > 1:
                role = "tied"
            else:
                role = "minority"
            for dataset in component:
                rows.append({"farm": farm, "asset": asset, "dataset": dataset, "role": role,
                             "version_size": len(component), "n_versions": len(components)})
    out = pd.DataFrame(rows, columns=columns)
    return out.sort_values(["farm", "asset", "dataset"], key=lambda s: s.map(_natural)).reset_index(drop=True)


def excluded_datasets(roles: pd.DataFrame) -> set[tuple[str, str]]:
    """(farm, dataset) pairs that must stay out of the source pool."""
    if roles.empty:
        return set()
    bad = roles[roles["role"].isin(EXCLUDED_ROLES)]
    return {(str(f), str(d)) for f, d in zip(bad["farm"], bad["dataset"])}
