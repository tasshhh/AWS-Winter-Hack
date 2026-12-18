"""Read the finished Parquets with a second engine. Rebuild pair membership independently."""
import duckdb as db,os,json
from pathlib import Path
from features import feature_columns, validate_feature_allowlist
os.chdir(Path(__file__).resolve().parents[1])
validate_feature_allowlist(feature_columns)
con=db.connect()
def sql(q):return con.execute(q)
sql("set threads=3;set memory_limit='4GB';set TimeZone='Asia/Kolkata'")
def fail(q):
 n=sql('select count(*) from ('+q+')').fetchone()[0]
 if n:raise ValueError((n,q))
for view,path in [('a','stage2a/*.parquet'),('p','stage2b/*.parquet'),('j','stage2c/journeys.parquet')]:
 sql(f"create view {view} as select * from read_parquet('{path}')")
fail("select train_no from read_parquet('stage2a/*.parquet',filename=true) group by train_no having count(distinct filename)>1")
fail("select * from a where date is null or date_diff('day', date '2025-12-01', cast(date as date)) not between 0 and 99")
fail("select * from a where reconstructed_seq is not null and reconstructed_seq not between 0 and 999")
fail("select journey_key from a group by journey_key having count(distinct journey_id)!=1")
fail("select journey_id from a group by journey_id having count(distinct journey_key)!=1")
fail("select event_key from a where event_key is not null group by event_key having count(*)!=1")
fail("select observation_id from a group by observation_id having count(*)!=1")
fail('select journey_key from j group by journey_key having count(*)!=1')
fail('select journey_id from j group by journey_id having count(*)!=1')
fail('select sample_id from p group by sample_id having count(*)!=1')
fail("select journey_key from j where first_t>=last_t or split<>case when last_t<timestamptz '2026-01-01 00:00:00+05:30' then 'train' when first_t>=timestamptz '2026-01-16 00:00:00+05:30' then 'test' when first_t>=timestamptz '2026-01-01 00:00:00+05:30' and last_t<timestamptz '2026-01-16 00:00:00+05:30' then 'validation' else 'boundary_quarantine' end")
fail("""select * from a where eligible_destination and (not (railway_zone in ('NCR','NR') or delhi_ncr) or is_origin or is_terminal or reconstructed_seq is null or reconstructed_seq<=1 or reconstructed_seq>=last_seq or halt_class!='confirmed_scheduled_halt' or reported!=1 or reported_at_ist<reliable_act_arrival_ist or reliable_act_arrival_ist is null or reported_at_ist is null or sch_arrival_ist is null or zone_conflict or timetable_status in ('inferred_pass_through','equal_time_unresolved'))""")
fail("""select * from (select eligible_destination,eligible_trigger,reported_at_ist,min(case when reported=1 and reliable_act_arrival_ist<=reported_at_ist then reported_at_ist end) over(partition by journey_key order by reconstructed_seq rows between 1 following and unbounded following) as later from a where reconstructed_seq is not null) where eligible_trigger<>(eligible_destination and (later is null or later>reported_at_ist))""")
print('scope, stale report and boundaries verified',flush=True)
policy=json.load(open('column_policy.json'))
expected_ctx_cols=list(policy['tables']['prediction_context.parquet'])
expected_tgt_cols=list(policy['tables']['prediction_targets.parquet'])
prohibited_cols={c for vals in policy['denylist_prohibited_categories'].values() for c in vals}
assert not (set(expected_ctx_cols)&prohibited_cols)
fail("""select train_type,train_type_normalized from a where train_type_normalized is null or train_type_normalized<>case upper(trim(train_type)) when 'MAIL/EXPRESS' then 'MEX' when 'SUPERFAST' then 'SUF' when 'EMU - DELHI' then 'EMU' else upper(trim(train_type)) end""")
fail("""select station_code,weather_mapping_valid from a where weather_mapping_valid is null or (eligible_trigger and weather_mapping_valid<>(station_code not in ('CKLA','SHGN'))) or (station_code in ('CKLA','SHGN') and weather_mapping_valid)""")
print('scope, stale report, train_type normalization, weather mapping validity and boundaries verified',flush=True)
total=0
for file in sorted(Path('stage2a').glob('*.parquet')):
 name=file.name
 sql(f"create or replace temp table ev as select * from 'stage2a/{name}' where eligible_destination")
 sql(f"create or replace temp table idx as select * from 'stage2b/{name}'")
 sql(f"create or replace temp table ctx as select *,split_part(filename,'/',-2) as cohort from read_parquet('context/*/{name}',filename=true)")
 sql(f"create or replace temp table tgt as select *,split_part(filename,'/',-2) as cohort from read_parquet('targets/*/{name}',filename=true)")
 ctx_cols=[r[0] for r in sql('describe ctx').fetchall() if r[0] not in ('filename','cohort')]
 tgt_cols=[r[0] for r in sql('describe tgt').fetchall() if r[0] not in ('filename','cohort')]
 assert ctx_cols==expected_ctx_cols,(name,ctx_cols,expected_ctx_cols)
 assert tgt_cols==expected_tgt_cols,(name,tgt_cols,expected_tgt_cols)
 assert not (set(ctx_cols)&prohibited_cols),(name,set(ctx_cols)&prohibited_cols)
 n=sql('select count(*) from idx').fetchone()[0]
 for tab in ['idx','ctx','tgt']:
  assert sql(f'select count(*),count(distinct sample_id) from {tab}').fetchone()==(n,n)
 fail('select event_key from ev group by event_key having count(*)>1')
 # Each stored ID must represent exactly one ordered pair in the expected set.
 m=sql("""select count(*) from ev x join ev y on x.journey_id=y.journey_id and x.reconstructed_seq<y.reconstructed_seq where x.eligible_trigger and x.reported_at_ist<y.reliable_act_arrival_ist""").fetchone()[0]
 assert m==n,(m,n)
 count=sql("""select count(*) from idx i join ctx c using(sample_id) join tgt t using(sample_id)
 join ev x on x.event_key=i.trigger_key join ev y on y.event_key=i.destination_key join j on i.journey_key=j.journey_key
 where c.cohort=i.split and t.cohort=i.split and j.split=i.split and x.journey_id=y.journey_id and c.journey_id=x.journey_id and j.journey_id=x.journey_id
 and c.trigger_id=x.observation_id and c.destination_event_id=y.observation_id and t.destination_event_id=y.observation_id
 and c.current_station_code=x.station_code and c.destination_station_code=y.station_code and c.train_no=x.train_no
 and c.train_type=x.train_type and c.train_type_normalized=x.train_type_normalized
 and c.weather_mapping_valid=x.weather_mapping_valid
 and x.eligible_trigger and x.reconstructed_seq<y.reconstructed_seq and i.sample_id=x.event_key*1000+y.reconstructed_seq
 and c.prediction_timestamp_ist=x.reported_at_ist and c.current_actual_arrival_ist=x.reliable_act_arrival_ist and c.current_scheduled_arrival_ist=x.sch_arrival_ist and c.destination_scheduled_arrival_ist=y.sch_arrival_ist
 and t.destination_reported_at_ist=y.reported_at_ist and t.destination_actual_arrival_ist=y.reliable_act_arrival_ist and x.reported_at_ist<y.reliable_act_arrival_ist
 and abs(c.current_delay_min-date_diff('microsecond',x.sch_arrival_ist,x.reliable_act_arrival_ist)/60000000.)<1e-8
 and c.suspicious_arrival=((c.current_delay_min<-30) and (c.reporting_latency_min>30))
 and abs(t.target_arrival_delay_min-date_diff('microsecond',y.sch_arrival_ist,y.reliable_act_arrival_ist)/60000000.)<1e-8
 and abs(t.target_delay_change_min+c.current_delay_min-t.target_arrival_delay_min)<1e-8
 and abs(t.actual_remaining_min-date_diff('microsecond',x.reported_at_ist,y.reliable_act_arrival_ist)/60000000.)<1e-8
 and abs(t.actual_remaining_min-c.scheduled_remaining_min-t.target_arrival_delay_min)<1e-8""").fetchone()[0]
 assert count==n,(name,count,n)
 fail("""select * from (select i.journey_key,min(c.prediction_timestamp_ist) as t0,max(t.destination_reported_at_ist) as t1,count(*) as cnt from idx i join ctx c using(sample_id) join tgt t using(sample_id) group by 1) q join j using(journey_key) where cnt!=samples or t0!=first_t or t1!=last_t""")
 total+=n;print(name,count,flush=True)
assert total==sql('select sum(samples) from j').fetchone()[0]
sql("create view context_all as select * from 'context/*/*.parquet'")
sql("create view targets_all as select * from 'targets/*/*.parquet'")
fail('select sample_id from context_all group by sample_id having count(*)!=1')
fail('select sample_id from targets_all group by sample_id having count(*)!=1')
assert sql('select count(*) from context_all').fetchone()[0]==total
assert sql('select count(*) from targets_all').fetchone()[0]==total
for train,x,y in [('12004','GZB','CNB'),('11124','BBK','LKO'),('12225','MLPR','ON')]:
 assert sql(f"select count(*) from context_all where train_no='{train}' and current_station_code='{x}' and destination_station_code='{y}' and journey_date='2025-12-01'").fetchone()[0]==1
assert sql("select count(*),count(distinct (current_station_code,destination_station_code)) from context_all where train_no='12004'").fetchone()==(1268,21)
fail("select * from context_all where train_no='12004' and (current_station_code in ('AMS','CPB','NDLS','LJN') or destination_station_code in ('AMS','CPB','NDLS','LJN'))")
fail("select * from context_all where weather_mapping_valid<>(current_station_code not in ('CKLA','SHGN'))")
assert sql("select count(*) from context_all where not weather_mapping_valid").fetchone()[0]==2492
ctx_cols=[r[0] for r in sql("describe context_all").fetchall()]
assert all(c in ctx_cols for c in feature_columns),set(feature_columns)-set(ctx_cols)
null_checks=" or ".join(f"{c} is null" for c in feature_columns)
fail(f"select * from context_all where {null_checks}")
print('PASS',total,'pairs. IDs, values, temporal windows and passenger checks.')
