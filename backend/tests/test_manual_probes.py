"""Manual probes must remain inert on import and without explicit live consent."""
import runpy
import socket
import sys
from pathlib import Path

import pytest

MANUAL = Path(__file__).resolve().parents[2] / "scripts" / "manual"


@pytest.mark.parametrize("script,args", [
    ("check_railradar.py", ["train"]),
    ("check_openweather.py", []),
])
def test_probe_is_opt_in(script, args, monkeypatch, tmp_path):
    def block(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(socket, "getaddrinfo", block)
    monkeypatch.setattr(socket.socket, "connect", block)
    monkeypatch.setenv("RAILRADAR_API_KEY", "offline-placeholder")
    monkeypatch.setenv("OPENWEATHER_API_KEY", "offline-placeholder")
    monkeypatch.setattr(sys, "argv", [script, *args])
    probe = runpy.run_path(str(MANUAL / script))
    with pytest.raises(SystemExit) as exc:
        probe["main"]()
    assert exc.value.code == 2
