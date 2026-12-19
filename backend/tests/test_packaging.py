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


def make_zip(path: Path, model, entry="models/h4_v1.sqlite", data=None, h6=None, h6_entry="models/h6_u1_v1.bin", h6_data=None):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("app/x.py", "x = 1")
        if model is not None:
            z.writestr(entry, data if data is not None else model.read_bytes())
        if h6 is not None:
            z.writestr(h6_entry, h6_data if h6_data is not None else h6.read_bytes())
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


def make_fake_h6(path: Path, size: int = 5421960, fill: bytes = b"\x01") -> Path:
    path.write_bytes(fill * size)
    return path


def test_h6_subcommand_validates_size_sha256_and_staging_guard(tmp_path):
    h6 = make_fake_h6(tmp_path / "h6_u1_v1.bin")
    sha = hashlib.sha256(h6.read_bytes()).hexdigest()
    ok = run("h6", h6, "--sha256", sha)
    info = json.loads(ok.stdout)
    assert ok.returncode == 0 and info["sha256"] == sha and info["size_bytes"] == 5421960

    # Wrong SHA-256 (default or explicit) rejected
    assert run("h6", h6).returncode != 0
    assert run("h6", h6, "--sha256", "00" * 32).returncode != 0

    # Wrong size rejected
    small = make_fake_h6(tmp_path / "small.bin", size=100)
    assert run("h6", small, "--sha256", hashlib.sha256(small.read_bytes()).hexdigest()).returncode != 0

    # Missing file rejected
    assert run("h6", tmp_path / "missing.bin").returncode != 0

    # Staging guard forbids H6 inside staging dir without deleting it
    stage = tmp_path / "dist" / "package"
    (stage / "models").mkdir(parents=True)
    inside = make_fake_h6(stage / "models" / "h6_u1_v1.bin")
    r = run("h6", inside, "--sha256", sha, "--forbid-under", stage)
    assert r.returncode != 0 and "staging" in (r.stderr + r.stdout)
    assert inside.exists()
    assert run("h6", h6, "--sha256", sha, "--forbid-under", stage).returncode == 0


def test_zip_h6_verification_and_unexpected_asset_rejection(tmp_path):
    m = make_model(tmp_path / "h4_v1.sqlite")
    h6 = tmp_path / "h6_u1_v1.bin"
    h6.write_bytes(b"h6-payload-bytes")

    # Model + H6 both identical -> OK
    both_zip = make_zip(tmp_path / "both.zip", m, h6=h6)
    ok = run("zip", both_zip, m, "--h6", h6)
    info = json.loads(ok.stdout)
    assert ok.returncode == 0 and info["h6"] == "models/h6_u1_v1.bin" and info["h6_identical_to_source"] is True

    # Missing H6 when --h6 requested -> fail
    assert run("zip", make_zip(tmp_path / "no_h6.zip", m), m, "--h6", h6).returncode != 0

    # Altered H6 -> fail
    assert run("zip", make_zip(tmp_path / "bad_h6.zip", m, h6=h6, h6_data=b"tampered"), m, "--h6", h6).returncode != 0

    # Unexpected H6 present when --h6 omitted -> fail (backward-compatible strictness)
    assert run("zip", both_zip, m).returncode != 0
    assert run("zip", make_zip(tmp_path / "only_h6.zip", None, h6=h6)).returncode != 0

    # H6-only when --h6 requested -> OK
    assert run("zip", make_zip(tmp_path / "only_h6_ok.zip", None, h6=h6), "--h6", h6).returncode == 0


def test_build_script_and_template_wire_h6_safely():
    assert '"h6", $h6' in SCRIPT
    assert SCRIPT.index('"h6", $h6') < SCRIPT.index("Remove-Item $stage")
    assert "Copy-Item -LiteralPath $h6" in SCRIPT
    assert '"--h6", $h6' in SCRIPT
    assert "H6Path" in SCRIPT and "H6Sha256" in SCRIPT

    template = (Path(__file__).parents[1] / "infra" / "app.yaml").read_text("utf-8")
    h6_param = template.split("H6Enabled:")[1].split("H6Path:")[0]
    assert 'Default: "0"' in h6_param
    assert template.count("FOG_H6_ENABLED: !Ref H6Enabled") == 2
    assert template.count("FOG_H6_PATH: !Ref H6Path") == 2
