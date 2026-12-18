"""Emit physical 24-field context and 7-field targets, strictly separated by whole journey split."""
from lookup import *
policy=json.load(open(root/'column_policy.json'))['tables']
SUSPICIOUS_EARLY_DELAY_MIN=-30
SUSPICIOUS_REPORTING_LATENCY_MIN=30
def flag_suspicious_arrival(df,delay_col='current_delay_min',latency_col='reporting_latency_min'):
 return (df[delay_col]<SUSPICIOUS_EARLY_DELAY_MIN)&(df[latency_col]>SUSPICIOUS_REPORTING_LATENCY_MIN)
def generate():
 authoritative=load_authoritative_weather_mapping()
 for path in sorted((root/'stage2b').glob('*.parquet')):
  ev=pd.read_parquet(root/'stage2a'/path.name)
  if 'train_type_normalized' not in ev.columns:
   normalize_train_type(ev)
  if 'weather_mapping_valid' not in ev.columns:
   add_weather_mapping_valid(ev, station_col='station_code', authoritative=authoritative)
  ev=ev[ev.eligible_destination].set_index('event_key')
  assert ev.index.is_unique
  for split,p in pd.read_parquet(path).groupby('split'):
   x=ev.loc[p.trigger_key].reset_index(drop=True)
   y=ev.loc[p.destination_key].reset_index(drop=True)
   assert x.eligible_trigger.all() and y.eligible_destination.all() and x.journey_id.eq(y.journey_id).all()
   s=x.sch_arrival_ist;t=x.reported_at_ist;now=x.reliable_act_arrival_ist
   ds=y.sch_arrival_ist;da=y.reliable_act_arrival_ist;dt=y.reported_at_ist
   assert (now<=t).all() and (t<da).all() and (da<=dt).all()
   def mins(v):return v.dt.total_seconds()/60
   ctx=pd.DataFrame(dict(sample_id=p.sample_id.to_numpy(),journey_id=x.journey_id,trigger_id=x.observation_id,destination_event_id=y.observation_id,train_no=x.train_no,journey_date=x.date,train_type=x.train_type,train_type_normalized=x.train_type_normalized,current_station_code=x.station_code,destination_station_code=y.station_code,current_zone=x.railway_zone,destination_zone=y.railway_zone,current_original_seq=x.original_seq.astype('int64'),destination_original_seq=y.original_seq.astype('int64'),prediction_timestamp_ist=t,current_scheduled_arrival_ist=s,current_actual_arrival_ist=now,destination_scheduled_arrival_ist=ds,current_delay_min=mins(now-s),reporting_latency_min=mins(t-now),scheduled_remaining_min=mins(ds-t),scheduled_segment_duration_min=mins(ds-s),weather_mapping_valid=x.weather_mapping_valid.astype(bool)))
   ctx.insert(
    ctx.columns.get_loc("reporting_latency_min") + 1,
    "suspicious_arrival",
    flag_suspicious_arrival(ctx))
   target=pd.DataFrame(dict(sample_id=ctx.sample_id,destination_event_id=y.observation_id,destination_actual_arrival_ist=da,destination_reported_at_ist=dt,target_arrival_delay_min=mins(da-ds),target_delay_change_min=mins(da-ds)-ctx.current_delay_min,actual_remaining_min=mins(da-t)))
   assert not target.isna().any().any() and np.allclose(target.actual_remaining_min,ctx.scheduled_remaining_min+target.target_arrival_delay_min)
   for kind,df in [('context',ctx),('targets',target)]:
    assert list(df)==list(policy['prediction_'+kind+'.parquet'])
    folder=root/kind/split;folder.mkdir(exist_ok=True,parents=True)
    save(df,folder/path.name)
  print(path.name,flush=True)
if __name__=='__main__':generate()
