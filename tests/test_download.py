import hashlib
import json

import pytest
from conftest import RangeHandler, dataset_yaml, run_script
from synthetic_care import zip_tree


@pytest.fixture
def served_zip(synthetic, server, tmp_path):
    z = zip_tree(synthetic, tmp_path / "served.zip")
    data = z.read_bytes()
    RangeHandler.payload, RangeHandler.hits, RangeHandler.honour_range = data, 0, True
    return f"http://127.0.0.1:{server.server_port}/z.zip", hashlib.md5(data).hexdigest(), data


def test_download_extract_and_keep_on_drive(served_zip, env, tmp_path):
    url, md5, _ = served_zip
    e = {**env, "CARE_DATASET_YAML": dataset_yaml(tmp_path, url, md5)}
    run_script("download_data.py", e)
    audit = env["CARE_RESULTS_ROOT"] / "00_audit"
    info = json.loads((audit / "download_info.json").read_text())
    assert info["md5_match"] and info["downloaded"] and info["zip_file_count"] > 0
    assert (env["CARE_DATA_ROOT"] / "SYNTHETIC_CARE_LIKE_NOT_REAL_DATA" / "README.md").exists()
    assert (audit / "zip_manifest.csv").exists()
    tree = (audit / "tree.txt").read_text()
    assert "  Wind Farm A/" in tree and "datasets/" not in tree  # two levels only

    # Drive flag: local zip is verified and copied to Drive without a new download
    hits = RangeHandler.hits
    run_script("download_data.py", e, args=["--keep-zip-on-drive"])
    assert env["CARE_ZIP_DRIVE_PATH"].exists() and RangeHandler.hits == hits

    # The Drive zip is reused when the local zip is gone
    env["CARE_ZIP_LOCAL_PATH"].unlink()
    res = run_script("download_data.py", e, args=["--keep-zip-on-drive"])
    assert "skipping download" in res.stdout and RangeHandler.hits == hits


def test_md5_mismatch_stops_before_extraction(served_zip, env, tmp_path):
    url, _, _ = served_zip
    e = {**env, "CARE_DATASET_YAML": dataset_yaml(tmp_path, url, "0" * 32)}
    res = run_script("download_data.py", e, check=False)
    assert res.returncode == 2 and "MD5 MISMATCH" in res.stderr
    assert not (env["CARE_DATA_ROOT"] / "SYNTHETIC_CARE_LIKE_NOT_REAL_DATA").exists()


@pytest.mark.parametrize("honour_range", [True, False])
def test_resume_from_partial_file(served_zip, env, tmp_path, honour_range):
    url, md5, data = served_zip
    RangeHandler.honour_range = honour_range
    local = env["CARE_ZIP_LOCAL_PATH"]
    local.parent.mkdir(parents=True)
    local.with_name(local.name + ".part").write_bytes(data[: len(data) // 2])
    e = {**env, "CARE_DATASET_YAML": dataset_yaml(tmp_path, url, md5)}
    run_script("download_data.py", e)
    assert local.read_bytes() == data
