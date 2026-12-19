"""Regression tests: legacy index safety, settled-outcome terminology, pair-level coverage, overnight dates."""
import json
import tempfile
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.deps import build_services
from app.engine import EngineResult, PredictionEngine, StopPrediction
from app.main import create_app
from app.providers.base import HaltInfo, Provenance, RunStatus, Sourced
from app.registry import Registry, Stop, Train
from app.timeutil import IST, ist_datetime

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=IST)
D = NOW.date()


def at(h, m=0, day=18):
    return datetime(2026, 12, day, h, m, tzinfo=IST)


# ---- 1. legacy numeric index can never resolve against a live (non-mock) timetable --------------------
def test_valid_numeric_index_never_maps_to_a_live_timetable_station():
    """Index 3 of 12004 is CNB in the frontend mock but TDL in the live timetable. The adapter must not guess."""
    mock = Registry()
    assert mock.get("12004").stops[3].code == "CNB"
    live = Registry.from_files()
    assert live.get("12004").stops[3].code == "TDL"  # the mismatch the audit found
    services = build_services(Settings(data_mode="fixture", cache_dir=tempfile.mkdtemp(prefix="fog-test-")),
                              registry=live, clock=lambda: NOW)
    c = TestClient(create_app(services))
    payload = {"id": "12004", "date": "2026-12-18", "from": 0, "to": 3, "start": 1000}
    r = c.post("/api/v1/frontend/v13/predictions", json=payload).json()
    assert r["supported"] is False and r["predictions"] == [] and r["destination"] is None
    # and in live modes the endpoint is disabled outright
    live_app = TestClient(create_app(build_services(
        Settings(data_mode="live_baseline", cache_dir=tempfile.mkdtemp(prefix="fog-test-")))))
    assert live_app.post("/api/v1/frontend/v13/predictions", json=payload).status_code == 409
    # explicit codes work and are unambiguous
    good = c.post("/api/v1/predictions", json={"train_number": "12004", "origin_date": "2026-12-18",
                                               "boarding_station": "NDLS", "destination_station": "CNB"}).json()
    assert good["destination_station"]["code"] == "CNB"


def test_valid_index_on_the_mock_inventory_still_maps_to_the_intended_station():
    services = build_services(Settings(cache_dir=tempfile.mkdtemp(prefix="fog-test-")), clock=lambda: NOW)
    r = TestClient(create_app(services)).post(
        "/api/v1/frontend/v13/predictions",
        json={"id": "12004", "date": "2026-12-18", "from": 0, "to": 3, "start": 1000}).json()
    assert r["destination_station"]["code"] == "CNB"


# ---- 2. settled outcomes never claim the passenger boarded ---------------------------------------------
class FakeRail:
    def __init__(self, status):
        self.status = status

    async def get_run_status(self, n, d, replay=None):
        return Sourced(self.status, Provenance("live", "test", "fetched", NOW, NOW))


def settled_client(conn_departed, arrival):
    """Primary 12004 has reached CNB at `arrival`; connecting 12003 at CNB has/hasn't left."""
    cnb = HaltInfo("CNB", "CNB", at(14), None, arrival, None, "observed", False)
    primary = RunStatus("12004", D, "CNB", arrival, 0.0, NOW, halts=(cnb,), arrival_delay_min=0.0, delay_basis="arrival")
    conn_halt = HaltInfo("CNB", "CNB", at(14, 5), at(14, 30), at(14, 5), at(14, 30), "observed", conn_departed)
    connecting = RunStatus("12003", D, "CNB", at(14, 5), 0.0, NOW, halts=(conn_halt,), arrival_delay_min=0.0)

    class Rail:
        async def get_run_status(self, n, d, replay=None):
            s = primary if n == "12004" else connecting
            return Sourced(s, Provenance("live", "test", "fetched", NOW, NOW))

    services = build_services(Settings(data_mode="live_baseline", cache_dir=tempfile.mkdtemp(prefix="fog-test-")),
                              rail=Rail(), clock=lambda: at(14, 40))
    return TestClient(create_app(services), raise_server_exceptions=False)


def conn_body(buffer=10):
    return {"train_number": "12004", "origin_date": "2026-12-18", "boarding_station": "GZB",
            "destination_station": "CNB", "session_id": "s",
            "commitment": {"type": "connection", "date": "2026-12-18", "time": "14:30", "buffer_minutes": buffer,
                           "connecting_train": "12003", "connecting_station": "CNB"}}


def test_connection_feasible_wording_does_not_claim_boarding():
    c = settled_client(conn_departed=True, arrival=at(14, 5))  # arrived 25 min before the 14:30 departure
    com = c.post("/api/v1/predictions", json=conn_body()).json()["commitment"]
    assert com["risk_level"] == "feasible" and com["connection_status"] == "departed"
    assert "cannot confirm" in com["advice"] and "boarded" in com["advice"]
    assert "made" not in com["risk_level"]


def test_connection_arrived_inside_buffer_is_infeasible_not_missed():
    c = settled_client(conn_departed=True, arrival=at(14, 25))  # 5 min before departure, 10 min buffer
    com = c.post("/api/v1/predictions", json=conn_body()).json()["commitment"]
    assert com["risk_level"] == "infeasible"


def test_connection_arrived_after_departure_is_missed():
    c = settled_client(conn_departed=True, arrival=at(14, 35))
    com = c.post("/api/v1/predictions", json=conn_body()).json()["commitment"]
    assert com["risk_level"] == "missed"
    assert "had already left" in com["advice"]


def test_settled_levels_alert_once_and_feasible_never_alerts():
    c = settled_client(conn_departed=True, arrival=at(14, 35))
    first = c.post("/api/v1/predictions", json=conn_body()).json()["alerts"]
    again = c.post("/api/v1/predictions", json=conn_body()).json()["alerts"]
    assert len(first["new"]) == 1 and first["new"][0]["level"] == "missed" and again["new"] == []
    ok = settled_client(conn_departed=True, arrival=at(14, 5)).post("/api/v1/predictions", json=conn_body()).json()
    assert ok["alerts"]["new"] == []


# ---- pair-level model coverage -------------------------------------------------------------------------
class RecordingEngine(PredictionEngine):
    method = "trained_model"

    def __init__(self):
        self.stops = None

    def predict(self, ctx):
        self.stops = [s.code for _, s in ctx.candidate_stops]
        return EngineResult("trained_model", "t", tuple(StopPrediction(i, 5.0) for i, _ in ctx.candidate_stops))


def pair_registry(pairs):
    stops = (Stop("A", "A", 600, "ml"), Stop("B", "B", 660, "ml"), Stop("C", "C", 720, "ml"),
             Stop("D", "D", 780, "terminal_carry_forward"))
    return Registry((Train("12345", "Pair Test", stops, 0, ml_pairs=frozenset(pairs)),))


def run_pair_case(pairs, last="A"):
    status = RunStatus("12345", D, last, at(10), 20.0, at(10, 1), arrival_delay_min=20.0, delay_basis="arrival")
    services = build_services(Settings(data_mode="live_ml", cache_dir=tempfile.mkdtemp(prefix="fog-test-")),
                              rail=FakeRail(status), registry=pair_registry(pairs), clock=lambda: at(10, 2))
    engine = RecordingEngine()
    services.select_engine = lambda: engine
    r = TestClient(create_app(services)).post("/api/v1/predictions", json={
        "train_number": "12345", "origin_date": "2026-12-18", "boarding_station": "A", "destination_station": "D"}).json()
    return r, engine


def test_model_only_sees_verified_pairs_others_get_baseline_labelled():
    r, engine = run_pair_case({("A", "B"), ("A", "C")})  # (A, D) is a terminal; (A, B) and (A, C) are verified
    assert engine.stops == ["B", "C"]
    basis = {p["station"]["code"]: p["basis"] for p in r["predictions"]}
    assert basis == {"B": "trained_model", "C": "trained_model", "D": "terminal_carry_forward"}
    # terminal carries the previous (model) prediction forward
    assert r["destination"]["predicted_delay_minutes"] == 5.0


def test_unverified_pair_is_never_sent_to_the_model():
    r, engine = run_pair_case({("A", "B")})  # (A, C) is NOT verified
    assert engine.stops == ["B"]
    basis = {p["station"]["code"]: p["basis"] for p in r["predictions"]}
    assert basis["B"] == "trained_model" and basis["C"] == "baseline_carry_forward"
    assert next(p for p in r["predictions"] if p["station"]["code"] == "C")["predicted_delay_minutes"] == 20.0


def test_train_without_pair_coverage_uses_baseline_only():
    r, engine = run_pair_case(set())
    assert engine.stops is None  # the model was never consulted
    assert {p["basis"] for p in r["predictions"]} == {"baseline_carry_forward", "terminal_carry_forward"}


def test_v22_pair_support_data_is_loaded_for_integration_trains():
    reg = Registry.from_files()
    t = reg.get("12004")
    assert t.pair_supported("GZB", "CNB") and t.pair_supported("ALJN", "TDL")
    assert not t.pair_supported("CNB", "GZB")  # reverse direction was never trained
    assert not t.pair_supported("NDLS", "CNB")  # origin is not a trigger in the training data
    assert reg.get("12003").pair_supported("ON", "GZB")
    data = json.loads((__import__("pathlib").Path(__file__).parents[1] / "app" / "data" / "ml_pairs.json").read_text("utf-8"))
    assert {"12004", "12003"} <= set(data["trains"]) and all(len(data["trains"][n]) == 21 for n in ("12004", "12003"))


# ---- boarding_date resolution uses the boarding stop's departure day -----------------------------------
def overnight_registry():
    stops = (Stop("ORG", "Origin", 23 * 60, "ml", 23 * 60 + 5),
             Stop("MID", "Mid", 24 * 60 + 40, "ml", 24 * 60 + 45),  # after midnight
             Stop("ARR", "Arrive", 26 * 60, "terminal_carry_forward"))
    return Registry((Train("22222", "Night Test", stops, 0),))


@pytest.mark.parametrize("field,value,origin,boarding", [
    ("boarding_date", "2026-12-19", "2026-12-18", "2026-12-19"),   # MID is on origin+1
    ("origin_date", "2026-12-18", "2026-12-18", "2026-12-19"),
])
def test_boarding_date_resolves_to_origin_date_via_departure_day(field, value, origin, boarding):
    stub = RunStatus("22222", D, "ORG", at(23, 10, 18), 0.0, at(23, 10, 18), arrival_delay_min=0.0, delay_basis="arrival")
    services = build_services(Settings(data_mode="live_baseline", cache_dir=tempfile.mkdtemp(prefix="fog-test-")),
                              rail=FakeRail(stub), registry=overnight_registry(), clock=lambda: at(23, 12, 18))
    r = TestClient(create_app(services)).post("/api/v1/predictions", json={
        "train_number": "22222", "boarding_station": "MID", "destination_station": "ARR", field: value}).json()
    assert (r["origin_date"], r["boarding_date"]) == (origin, boarding) and r["journey_id"] == "22222-2026-12-18"


def test_boarding_at_the_origin_after_midnight_departure_uses_the_departure_day():
    # Arrival 23:55, departure 00:05 next day: passengers board on origin+1, not origin.
    stops = (Stop("ORG", "Origin", 600, "ml", 600), Stop("JN", "Junction", 23 * 60 + 55, "ml", 24 * 60 + 5),
             Stop("END", "End", 26 * 60, "terminal_carry_forward"))
    t = Train("33333", "Junction Test", stops, 0)
    assert t.boarding_day_offset(1) == 1 and t.stops[1].sched_min // 1440 == 0


# ---- inventory validation + data-driven loading --------------------------------------------------------
def test_inventory_loader_rejects_bad_data_and_supports_adding_a_train(tmp_path):
    good = {"77777": {"name": "Added Express", "source": "test", "stops": [
        {"code": "AAA", "name": "A", "arr": None, "dep": 600}, {"code": "BBB", "name": "B", "arr": 700, "dep": 702},
        {"code": "CCC", "name": "C", "arr": 800, "dep": None}]}}
    (tmp_path / "trains.json").write_text(json.dumps(good), "utf-8")
    reg = Registry.from_files(tmp_path / "trains.json", tmp_path / "none.json")  # no pairs file: baseline only
    t = reg.get("77777")
    assert t.coverage_verified is False and [s.coverage for s in t.stops] == ["baseline_only", "baseline_only", "terminal_carry_forward"]
    (tmp_path / "pairs.json").write_text(json.dumps({"trains": {"77777": [["AAA", "BBB"]]}}), "utf-8")
    assert Registry.from_files(tmp_path / "trains.json", tmp_path / "pairs.json").get("77777").pair_supported("AAA", "BBB")
    backwards = json.loads(json.dumps(good)); backwards["77777"]["stops"][1]["arr"] = 500
    (tmp_path / "bad.json").write_text(json.dumps(backwards), "utf-8")
    with pytest.raises(ValueError):
        Registry.from_files(tmp_path / "bad.json", tmp_path / "none.json")
    dup = json.loads(json.dumps(good)); dup["77777"]["stops"][2]["code"] = "AAA"
    (tmp_path / "dup.json").write_text(json.dumps(dup), "utf-8")
    with pytest.raises(ValueError):
        Registry.from_files(tmp_path / "dup.json", tmp_path / "none.json")


def test_12398_recorded_response_parses_and_matches_inventory():
    import datetime as dt
    from app.providers.railradar_parser import parse_live_status
    raw = json.loads((__import__("pathlib").Path(__file__).parent / "fixtures" / "railradar_live_12398_inprogress_20261219.json").read_text("utf-8"))
    run = parse_live_status(raw, "12398", dt.date(2026, 12, 19))
    train = Registry.from_files().get("12398")
    assert train.index_of(run.last_station_code) is not None and run.last_station_code == "ALJN"
    assert train.pair_supported("CNB", "PRYJ") and not train.pair_supported("NDLS", "PRYJ")
    assert train.stops[train.index_of("DDU")].coverage == "none"  # beyond the verified pairs: no prediction


def test_12454_not_started_recording_is_a_clean_unavailable_and_inventory_is_valid():
    import datetime as dt
    import pytest
    from app.errors import ProviderUnavailable
    from app.providers.railradar_parser import parse_live_status
    raw = json.loads((__import__("pathlib").Path(__file__).parent / "fixtures" / "railradar_live_12454_notstarted_20261219.json").read_text("utf-8"))
    with pytest.raises(ProviderUnavailable):  # nothing observed yet: no delay can be reported
        parse_live_status(raw, "12454", dt.date(2026, 12, 19))
    train = Registry.from_files().get("12454")
    assert train.boarding_day_offset(train.index_of("SBDR")) == 1  # overnight: past midnight
    assert train.pair_supported("CNB", "SBDR") and train.stops[train.index_of("CPU")].coverage == "none"


def test_12420_recorded_response_parses_and_pairs_are_forward_only():
    import datetime as dt
    from app.providers.railradar_parser import parse_live_status
    raw = json.loads((__import__("pathlib").Path(__file__).parent / "fixtures" / "railradar_live_12420_inprogress_20261219.json").read_text("utf-8"))
    run = parse_live_status(raw, "12420", dt.date(2026, 12, 19))
    train = Registry.from_files().get("12420")
    assert run.last_station_code == "HRS" and run.delay_basis == "departure"  # predicted halts are never treated as observed
    assert train.pair_supported("HRS", "CNB") and not train.pair_supported("CNB", "HRS")
    assert all(train.index_of(a) < train.index_of(b) for a, b in train.ml_pairs)


def test_12302_not_started_recording_overnight_and_limited_coverage():
    train = Registry.from_files().get("12302")
    assert train.boarding_day_offset(train.index_of("PRYJ")) == 0 and train.boarding_day_offset(train.index_of("DDU")) == 1
    assert train.pair_supported("CNB", "PRYJ")
    assert train.stops[train.index_of("GAYA")].coverage == "none"


def test_12034_cancelled_and_future_recordings_are_unavailable_not_errors():
    import datetime as dt
    import pytest
    from app.errors import ProviderUnavailable
    from app.providers.railradar_parser import parse_live_status
    fx = __import__("pathlib").Path(__file__).parent / "fixtures"
    for name, day in (("railradar_live_12034_cancelled_20261219.json", dt.date(2026, 12, 19)),
                      ("railradar_live_12034_notstarted_20261221.json", dt.date(2026, 12, 21))):
        with pytest.raises(ProviderUnavailable):
            parse_live_status(json.loads((fx / name).read_text("utf-8")), "12034", day)
    train = Registry.from_files().get("12034")
    assert [s.code for s in train.stops] == ["NDLS", "GZB", "ALJN", "ETW", "CNB"] and train.pair_supported("GZB", "ETW")


def test_12419_completed_recording_parses_with_recovery_and_origin_without_observation():
    import datetime as dt
    from app.providers.railradar_parser import parse_live_status
    raw = json.loads((__import__("pathlib").Path(__file__).parent / "fixtures" / "railradar_live_12419_completed_20261219.json").read_text("utf-8"))
    run = parse_live_status(raw, "12419", dt.date(2026, 12, 19))
    assert run.run_state == "completed" and run.last_station_code == "NDLS" and run.delay_min == 1  # recovered from 49
    train = Registry.from_files().get("12419")
    assert train.stops[0].code == "LKO" and train.stops[-1].code == "NDLS" and train.coverage_verified
