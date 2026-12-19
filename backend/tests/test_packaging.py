"""build_lambda.ps1 / verify_package.py: the model is validated first, never deleted, and verified inside the ZIP."""
import hashlib
import json
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

VERIFY = Path(__file__).parents[1] / "infra" / "verify_package.py"
SCRIPT = (Path(__file__).parents[1] / "infra" / "build_lambda.ps1").read_text("utf-8")


def run(*args):
    return subprocess.run([sys.executable, str(VERIFY), *map(str, args)], capture_output=True, text=True)


def make_model(path: Path, identity="ab" * 32):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE meta (key TEXT, value TEXT)")
    con.execute("INSERT INTO meta VALUES ('manifest_sha256', ?)", (identity,))
    con.commit()
    con.close()
    return path


def make_zip(path: Path, model, entry="models/h4_v1.sqlite", data=None):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("app/x.py", "x = 1")
        if model is not None:
            z.writestr(entry, data if data is not None else model.read_bytes())
    return path


def test_model_is_validated_and_checksums_are_enforced(tmp_path):
    m = make_model(tmp_path / "h4_v1.sqlite")
    ok = run("model", m)
    info = json.loads(ok.stdout)
    assert ok.returncode == 0 and info["sha256"] == hashlib.sha256(m.read_bytes()).hexdigest()
    assert info["model_identity"] == "ab" * 32
    assert run("model", m, "--sha256", info["sha256"], "--identity", "ab" * 32).returncode == 0
    assert run("model", m, "--sha256", "00" * 32).returncode != 0
    assert run("model", m, "--identity", "cd" * 32).returncode != 0


@pytest.mark.parametrize("kind", ["missing", "empty", "not_sqlite", "no_meta"])
def test_bad_models_are_rejected_before_anything_is_deleted(tmp_path, kind):
    p = tmp_path / "m.sqlite"
    if kind == "empty":
        p.write_bytes(b"")
    elif kind == "not_sqlite":
        p.write_bytes(b"hello world" * 10)
    elif kind == "no_meta":
        con = sqlite3.connect(p)
        con.execute("CREATE TABLE other (a)")
        con.commit()
        con.close()
    assert run("model", p).returncode != 0


def test_zip_must_contain_an_identical_model(tmp_path):
    m = make_model(tmp_path / "h4_v1.sqlite")
    assert run("zip", make_zip(tmp_path / "ok.zip", m), m).returncode == 0
    assert run("zip", make_zip(tmp_path / "missing.zip", None), m).returncode != 0
    assert run("zip", make_zip(tmp_path / "wrongpath.zip", m, entry="h4_v1.sqlite"), m).returncode != 0
    assert run("zip", make_zip(tmp_path / "altered.zip", m, data=m.read_bytes() + b"x"), m).returncode != 0


def test_a_build_without_a_model_must_not_contain_one(tmp_path):
    m = make_model(tmp_path / "h4_v1.sqlite")
    assert run("zip", make_zip(tmp_path / "none.zip", None)).returncode == 0
    assert run("zip", make_zip(tmp_path / "unexpected.zip", m)).returncode != 0


def test_build_script_never_wipes_dist_and_validates_before_deleting():
    assert "Remove-Item $dist -Recurse" not in SCRIPT  # the old destructive line
    assert SCRIPT.index('"model", $model') < SCRIPT.index("Remove-Item $stage")  # validate first
    assert "Remove-Item $stage -Recurse -Force" in SCRIPT and "Copy-Item -LiteralPath $model" in SCRIPT
    assert '"zip", $zip' in SCRIPT and "ModelSha256" in SCRIPT and "ModelIdentity" in SCRIPT


def test_a_model_inside_the_staging_folder_is_refused_before_anything_is_deleted(tmp_path):
    stage = tmp_path / "dist" / "package"
    (stage / "models").mkdir(parents=True)
    inside = make_model(stage / "models" / "h4_v1.sqlite")
    r = run("model", inside, "--forbid-under", stage)
    assert r.returncode != 0 and "staging" in (r.stderr + r.stdout)
    assert inside.exists()  # the check itself never touches the file
    outside = make_model(tmp_path / "dist" / "h4_v1.sqlite")  # the documented location is fine
    assert run("model", outside, "--forbid-under", stage).returncode == 0
    sibling = make_model(tmp_path / "dist" / "package-old.sqlite")  # a similar name is not "inside"
    assert run("model", sibling, "--forbid-under", stage).returncode == 0


def test_build_script_passes_the_staging_guard():
    assert '"--forbid-under", $stage' in SCRIPT
