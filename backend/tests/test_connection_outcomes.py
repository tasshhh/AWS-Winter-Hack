"""Regression tests for the three connection-outcome audit cases and the passenger/internal message split."""
import tempfile
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.deps import build_services
from app.errors import AppError
from app.main import create_app
from app.providers.base import HaltInfo, Provenance, RunStatus, Sourced
from app.registry import Registry
from app.timeutil import IST

D = datetime(2026, 12, 18, tzinfo=IST).date()
NOW = datetime(2026, 12, 18, 16, 40, tzinfo=IST)


def at(h, m=0):
    return datetime(2026, 12, 18, h, m, tzinfo=IST)


class Rail:
    def __init__(self, primary, connecting):
        self.by_train = {"12004": primary, "12003": connecting}

    async def get_run_status(self, number, origin_date, replay=None):
        return Sourced(self.by_train[number], Provenance("live", "test", "fetched", NOW, NOW))


def primary_status(*, as_of=None, delay=5.0, cnb_sched=at(16, 45), completed_arrival=None, last="PHD",
                   observed=at(16, 7)):
    """12004 heading for CNB. `completed_arrival` makes it a finished journey with that actual arrival."""
    if completed_arrival is not None:
        cnb = HaltInfo("CNB", "CNB", cnb_sched, None, completed_arrival, None, "observed", False)
        return RunStatus("12004", D, "CNB", completed_arrival, 0.0, completed_arrival + timedelta(minutes=1),
                         halts=(cnb,), arrival_delay_min=0.0, delay_basis="arrival")
    cnb = HaltInfo("CNB", "CNB", cnb_sched, None, None, None, None, False)
    last_halt = HaltInfo(last, last, at(16, 0), at(16, 2), observed - timedelta(minutes=2), observed, "observed", True)
    return RunStatus("12004", D, last, observed, delay, as_of or NOW - timedelta(minutes=2),
                     halts=(last_halt, cnb), arrival_delay_min=delay, departure_delay_min=delay, delay_basis="departure")


def connecting_status(*, sched_dep=at(16, 30), dep=None, provenance="predicted", departed=False, as_of=None, delay=5.0):
    halt = HaltInfo("CNB", "CNB", sched_dep - timedelta(minutes=5), sched_dep, None, dep, provenance, departed)
    return RunStatus("12003", D, "ON", at(16, 10), delay, as_of or NOW - timedelta(minutes=2), halts=(halt,),
                     arrival_delay_min=delay, departure_delay_min=delay, delay_basis="arrival")


def run(primary, connecting, *, now=NOW, entered="16:30", buffer=0, rail_cls=Rail):
    settings = Settings(data_mode="live_baseline", cache_dir=tempfile.mkdtemp(prefix="fog-test-"))
    services = build_services(settings, rail=rail_cls(primary, connecting), registry=Registry.from_files(),
                              clock=lambda: now)
    c = TestClient(create_app(services), raise_server_exceptions=False)
    body = {"train_number": "12004", "origin_date": "2026-12-18", "boarding_station": "NDLS",
            "destination_station": "CNB", "session_id": "s1",
            "commitment": {"type": "connection", "date": "2026-12-18", "time": entered, "buffer_minutes": buffer,
                           "connecting_train": "12003", "connecting_station": "CNB"}}
    resp = c.post("/api/v1/predictions", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


# ---- 1. estimated departure in the past with no observed departure -------------------------------------
def test_past_estimate_is_unconfirmed_not_replaced_by_now_and_never_feasible():
    # Provider predicts a 16:35 departure, but it is 16:40 and nothing says the train left. Our train arrived at 16:38.
    # The old code replaced the estimate with "now" (16:40), giving deadline 16:40 and the verdict "feasible".
    r = run(primary_status(completed_arrival=at(16, 38)),
            connecting_status(dep=at(16, 35), provenance="predicted"))
    dep, com = r["commitment"]["connection"]["departure"], r["commitment"]
    assert dep["departure_state"] == "unconfirmed" and dep["already_departed"] is False
    assert dep["live_estimate"].startswith("2026-12-18T16:35")  # the railway's estimate, untouched
    assert dep["used"].startswith("2026-12-18T16:35") and not dep["used"].startswith("2026-12-18T16:40")
    assert com["connection_status"] == "unconfirmed"
    assert com["risk_level"] == "unknown" and com["available"] is False and com["margin_minutes"] is None
    assert "could not be confirmed" in com["unavailable_reason"]
    assert r["alerts"]["new"] == []  # nothing is asserted, so nothing to alert on


def test_carry_forward_estimate_in_the_past_is_also_unconfirmed():
    r = run(primary_status(completed_arrival=at(16, 38)),
            connecting_status(dep=None, provenance=None, delay=3.0))  # scheduled 16:30 + 3 min = 16:33 < now
    dep = r["commitment"]["connection"]["departure"]
    assert dep["live_estimate_basis"] == "carry_forward_delay" and dep["departure_state"] == "unconfirmed"
    assert r["commitment"]["risk_level"] == "unknown"


def test_provider_departed_flag_without_an_observation_is_unconfirmed():
    r = run(primary_status(completed_arrival=at(16, 38)),
            connecting_status(dep=at(16, 33), provenance="predicted", departed=True))
    dep = r["commitment"]["connection"]["departure"]
    assert dep["departure_state"] == "unconfirmed" and dep["already_departed"] is False
    assert r["commitment"]["risk_level"] == "unknown"


def test_a_future_estimate_is_pending_and_still_forecast():
    r = run(primary_status(), connecting_status(sched_dep=at(17, 0), dep=at(17, 5), provenance="predicted"),
            entered="17:00", buffer=10)
    dep, com = r["commitment"]["connection"]["departure"], r["commitment"]
    assert dep["departure_state"] == "pending" and com["connection_status"] == "pending"
    assert com["risk_level"] in ("normal", "warning", "critical")


# ---- 2. "missed" only on reliable evidence -------------------------------------------------------------
DEPARTED = dict(dep=at(16, 33), provenance="observed", departed=True)


def test_departed_connection_with_stale_primary_data_is_unknown_not_missed():
    r = run(primary_status(as_of=NOW - timedelta(minutes=45)), connecting_status(**DEPARTED))
    com = r["commitment"]
    assert r["stale"] is True and com["connection_status"] == "departed"
    assert com["risk_level"] == "unknown" and com["available"] is False
    assert "cannot yet tell" in com["unavailable_reason"] and r["alerts"]["new"] == []


def test_departed_connection_with_overdue_primary_is_unknown_not_missed():
    # CNB was due 16:20 (+5 delay = 16:25) and nothing has been reported by 16:40: the ETA is overdue.
    r = run(primary_status(cnb_sched=at(16, 20)), connecting_status(**DEPARTED))
    assert r["destination"]["unavailable_reason"] and r["predictions"][-1]["state"] == "overdue"
    assert r["commitment"]["risk_level"] == "unknown" and r["alerts"]["new"] == []


def test_departed_connection_with_primary_data_older_than_the_departure_is_unknown():
    # Fresh enough to be trusted (10 min old) but it predates the 16:33 departure, so it proves nothing.
    r = run(primary_status(as_of=at(16, 30)), connecting_status(**DEPARTED))
    assert r["stale"] is False
    assert r["commitment"]["risk_level"] == "unknown"


def test_departed_connection_with_a_train_observation_after_the_departure_is_missed():
    # Our train was actually seen en route at 16:36, after the 16:33 departure, and has not reached CNB.
    r = run(primary_status(as_of=at(16, 38), observed=at(16, 36)), connecting_status(**DEPARTED))
    com = r["commitment"]
    assert com["risk_level"] == "missed" and com["available"] is True
    assert r["alerts"]["new"][0]["level"] == "missed"


def test_a_refreshed_response_without_a_new_train_observation_is_not_evidence_of_missed():
    # lastUpdatedAt is 16:38 (fresh, after the 16:33 departure) but the train's last confirmed observation is
    # 16:07: nothing proves where it was when the connecting train left.
    r = run(primary_status(as_of=at(16, 38), observed=at(16, 7)), connecting_status(**DEPARTED))
    com = r["commitment"]
    assert r["stale"] is False
    assert com["risk_level"] == "unknown" and com["available"] is False and r["alerts"]["new"] == []
    assert "cannot yet tell" in com["unavailable_reason"]


def test_an_observation_exactly_at_the_departure_is_not_proof_either():
    r = run(primary_status(as_of=at(16, 38), observed=at(16, 33)), connecting_status(**DEPARTED))
    assert r["commitment"]["risk_level"] == "unknown"


# ---- case 2: provider says departed but gives no observed departure ------------------------------------
@pytest.mark.parametrize("dep,provenance", [
    (at(16, 55), "predicted"),   # a calculated estimate that is still in the future
    (at(16, 55), None),
    (None, None),                # no departure time at all
])
def test_provider_departed_without_an_observed_departure_is_always_unconfirmed(dep, provenance):
    r = run(primary_status(), connecting_status(sched_dep=at(16, 50), dep=dep, provenance=provenance, departed=True),
            entered="16:50", buffer=10)
    d, com = r["commitment"]["connection"]["departure"], r["commitment"]
    assert d["departure_state"] == "unconfirmed" and d["already_departed"] is False
    assert com["connection_status"] == "unconfirmed" and com["risk_level"] == "unknown"
    assert com["available"] is False and com["margin_minutes"] is None and r["alerts"]["new"] == []


# ---- case 3: an expired passenger-entered time is not a basis for a forecast ---------------------------
class FailingRail(Rail):
    async def get_run_status(self, number, origin_date, replay=None):
        if number == "12003":
            raise AppError("down", code="provider_unavailable", status_code=503)
        return await super().get_run_status(number, origin_date, replay)


def assert_unconfirmed_not_forecast(r):
    com, dep = r["commitment"], r["commitment"]["connection"]["departure"]
    assert dep["departure_state"] == "unconfirmed" and dep["used_source"] == "passenger_entered"
    assert com["connection_status"] == "unconfirmed" and com["risk_level"] == "unknown"
    assert com["available"] is False and com["margin_minutes"] is None
    assert r["alerts"]["new"] == []  # no critical (or any) alert from an expired time
    assert any("already passed" in w for w in r["warnings"])


def test_expired_entered_time_with_stale_live_data_is_unconfirmed():
    # Entered 16:30, now 16:40; live data for the connecting train is 45 minutes old, so it is rejected.
    assert_unconfirmed_not_forecast(run(primary_status(), connecting_status(as_of=NOW - timedelta(minutes=45))))


def test_expired_entered_time_with_unavailable_live_data_is_unconfirmed():
    r = run(primary_status(), None, rail_cls=FailingRail)
    assert_unconfirmed_not_forecast(r)


def test_expired_entered_time_with_a_future_dated_live_observation_is_unconfirmed():
    assert_unconfirmed_not_forecast(run(primary_status(), connecting_status(as_of=NOW + timedelta(minutes=30))))


def test_a_future_entered_time_with_unavailable_live_data_is_still_forecast():
    r = run(primary_status(), None, rail_cls=FailingRail, entered="17:30", buffer=10)
    assert r["commitment"]["connection"]["departure"]["departure_state"] == "not_checked"
    assert r["commitment"]["risk_level"] in ("normal", "warning", "critical")


@pytest.mark.parametrize("arrival,level", [(at(16, 20), "feasible"), (at(16, 31), "infeasible"), (at(16, 36), "missed")])
def test_observed_arrival_still_gives_a_definitive_outcome(arrival, level):
    r = run(primary_status(completed_arrival=arrival), connecting_status(**DEPARTED), buffer=5)  # deadline 16:28
    assert r["commitment"]["risk_level"] == level


# ---- 3. departure warnings follow the source actually used ---------------------------------------------
def departure_warnings(r):
    return [w for w in r["warnings"] if "departure time you entered" in w or "entered departure" in w
            or "departure time is being used" in w or "railway's time is being used" in w]


def test_mismatch_with_stale_railway_data_does_not_claim_the_railway_time_is_used():
    # Railway schedule 17:30 vs entered 16:30 (60 min apart) AND the connecting train's data is 45 min old.
    r = run(primary_status(), connecting_status(sched_dep=at(17, 30), dep=at(17, 35), as_of=NOW - timedelta(minutes=45)))
    dep = r["commitment"]["connection"]["departure"]
    assert dep["used_source"] == "passenger_entered" and dep["entered_time_suspect"] is True
    assert not any("railway's time is being used" in w for w in r["warnings"])
    assert any("Your entered time is being used" in w for w in r["warnings"])
    assert len([w for w in r["warnings"] if "differs from the railway's schedule" in w]) == 1


def test_mismatch_with_fresh_railway_data_says_the_railway_time_is_used():
    r = run(primary_status(), connecting_status(sched_dep=at(17, 30), dep=at(17, 35), provenance="predicted"))
    dep = r["commitment"]["connection"]["departure"]
    assert dep["used_source"] == "live_estimate" and dep["entered_time_suspect"] is True
    assert any("The railway's time is being used" in w for w in r["warnings"])
    assert not any("entered time is being used" in w.lower() for w in r["warnings"])


def test_each_departure_source_yields_one_consistent_message():
    for status, expected_source in (
        (connecting_status(sched_dep=at(16, 50), dep=at(16, 55), provenance="predicted"), "live_estimate"),
        (connecting_status(sched_dep=at(16, 50), dep=at(16, 55), as_of=NOW - timedelta(minutes=45)), "passenger_entered"),
    ):
        r = run(primary_status(), status, entered="16:50")
        assert r["commitment"]["connection"]["departure"]["used_source"] == expected_source
        claims_railway = any("railway's time is being used" in w for w in r["warnings"])
        claims_entered = any("entered time is being used" in w.lower() or "entered departure time is being used" in w.lower()
                             for w in r["warnings"])
        assert not (claims_railway and claims_entered)  # never both


# ---- passenger-facing warnings vs internal diagnostics --------------------------------------------------
INTERNAL_TERMS = ("heuristic", "provisional", "carry-forward", "carry forward", "baseline", "uncertainty",
                  "model", " ML", "sigma", "fallback", "quota", "budget", "not independently verified")


def assert_clean(resp):
    for w in resp["warnings"]:
        assert not any(t.lower() in w.lower() for t in INTERNAL_TERMS), w
    for field in ("advice", "unavailable_reason"):
        text = (resp.get("commitment") or {}).get(field) or ""
        assert not any(t.lower() in text.lower() for t in INTERNAL_TERMS), text


def test_passenger_warnings_carry_no_internal_terminology_but_diagnostics_do():
    scenarios = [
        run(primary_status(), connecting_status(sched_dep=at(17, 0), dep=at(17, 5), provenance="predicted"), entered="17:00", buffer=10),
        run(primary_status(), connecting_status(sched_dep=at(17, 0), dep=None, provenance=None), entered="17:00", buffer=10),
        run(primary_status(as_of=NOW - timedelta(minutes=45)), connecting_status(**DEPARTED)),
        run(primary_status(completed_arrival=at(16, 38)), connecting_status(dep=at(16, 35))),
    ]
    for r in scenarios:
        assert_clean(r)
        diagnostics = " ".join(r["debug"]["diagnostics"]).lower()
        assert "heuristic" in diagnostics and "provisional" in diagnostics
    assert any("carry-forward" in d for d in scenarios[1]["debug"]["diagnostics"])


def test_genuine_freshness_and_unavailable_messages_stay_passenger_facing():
    r = run(primary_status(as_of=NOW - timedelta(minutes=45)),
            connecting_status(sched_dep=at(17, 0), dep=at(17, 5), as_of=NOW - timedelta(minutes=45)),
            entered="17:00", buffer=10)
    assert any("45 minutes ago" in w for w in r["warnings"])  # stale railway data: shown to the passenger
    assert any("out of date" in w for w in r["warnings"])  # connecting train data unavailable: shown


def test_fixture_mode_still_shows_demo_labels_to_the_passenger():
    services = build_services(Settings(cache_dir=tempfile.mkdtemp(prefix="fog-test-")), clock=lambda: NOW)
    r = TestClient(create_app(services)).post("/api/v1/predictions", json={
        "train_number": "12004", "origin_date": "2026-12-18", "boarding_station": "NDLS", "destination_station": "CNB",
        "commitment": {"type": "personal", "date": "2026-12-18", "time": "15:30", "buffer_minutes": 15,
                       "priority": 3}}).json()
    assert any("Demonstration data" in w for w in r["warnings"])
    assert any("simulated demo data" in w for w in r["warnings"])
    assert_clean(r)
