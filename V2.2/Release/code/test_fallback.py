from fallback import estimate
from datetime import datetime,timezone,timedelta
now=datetime(2026,1,3,7,tzinfo=timezone.utc)
sched=now+timedelta(hours=1)
def run(**k):
    return estimate(**(dict(in_scope=True,scheduled_eta=sched,as_of=now,latest_delay_min=20,report_time=now,reliable_report=True,ml_delay_min=90)|k))
assert run()[1]==sched+timedelta(minutes=20)
assert run(validated_ml=True)[1]==sched+timedelta(minutes=90)
assert run(reliable_report=False)[1]==sched
assert run(in_scope=False)[1] is None
assert run(terminal=True,validated_ml=True,penultimate_delay_min=10)[1]==sched+timedelta(minutes=10)
assert run(terminal=True,validated_ml=True,penultimate_delay_min=10,penultimate_reached=True)[1]==sched+timedelta(minutes=20)
assert run(scheduled_eta=now-timedelta(hours=2))[1] is None
try:run(report_time=now+timedelta(seconds=1))
except ValueError:pass
else:raise AssertionError()
print('8 checks passed')
