import hashlib
import http.server
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from synthetic_care import make_synthetic_care, zip_tree  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def run_script(name, env_extra, check=True, args=()):
    env = {**os.environ, **{k: str(v) for k, v in env_extra.items()}}
    res = subprocess.run([sys.executable, str(REPO / "scripts" / name), *args], env=env,
                         capture_output=True, text=True)
    if check:
        assert res.returncode == 0, res.stdout + res.stderr
    return res


@pytest.fixture
def synthetic(tmp_path):
    return make_synthetic_care(tmp_path / "src")


@pytest.fixture
def env(tmp_path):
    return {"CARE_DATA_ROOT": tmp_path / "raw", "CARE_ZIP_LOCAL_PATH": tmp_path / "raw" / "z.zip",
            "CARE_ZIP_DRIVE_PATH": tmp_path / "drive" / "z.zip", "CARE_CACHE_ROOT": tmp_path / "cache",
            "CARE_RESULTS_ROOT": tmp_path / "results"}


class RangeHandler(http.server.BaseHTTPRequestHandler):
    payload = b""
    hits = 0
    honour_range = True

    def do_GET(self):
        type(self).hits += 1
        data, rng = self.payload, self.headers.get("Range")
        m = re.match(r"bytes=(\d+)-", rng or "")
        if m and self.honour_range:
            start = int(m.group(1))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            body = data[start:]
        else:
            self.send_response(200)
            body = data
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


def dataset_yaml(tmp_path, url, md5):
    cfg = yaml.safe_load((REPO / "configs" / "dataset.yaml").read_text())
    cfg["zenodo"].update(url=url, md5=md5)
    p = tmp_path / "dataset_test.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p
