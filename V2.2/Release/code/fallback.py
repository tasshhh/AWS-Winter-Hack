"""Arrival selection. Callers supply a checked route, timestamps and independently validated ML approval."""
from datetime import timedelta
from math import isfinite

def estimate(*, in_scope, scheduled_eta, as_of, latest_delay_min=None,
             report_time=None, reliable_report=False, terminal=False,
             penultimate_delay_min=None, penultimate_reached=False,
             validated_ml=False, ml_delay_min=None):
    def ok(v):
        return v is not None and isfinite(v)
    if not in_scope:
        return 'unsupported', None
    if scheduled_eta is None:
        return 'unavailable', None
    if scheduled_eta.tzinfo is None or as_of.tzinfo is None:
        raise ValueError('Use timezone-aware timestamps')
    if report_time is not None and report_time > as_of:
        raise ValueError('Future train report')
    live = reliable_report and report_time is not None and ok(latest_delay_min)
    if not live:
        return 'schedule only - live estimate unavailable', scheduled_eta
    if terminal and not penultimate_reached and validated_ml and ok(penultimate_delay_min):
        delay, label = penultimate_delay_min, 'terminal projection'
    elif not terminal and validated_ml and ok(ml_delay_min):
        delay, label = ml_delay_min, 'model estimate'
    else:
        delay, label = latest_delay_min, 'terminal projection from observed delay' if terminal else 'current delay carried forward'
    eta = scheduled_eta + timedelta(minutes=float(delay))
    if eta < as_of:
        return 'overdue - updated estimate unavailable', None
    return label, eta
