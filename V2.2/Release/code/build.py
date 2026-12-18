"""V2.2 winter snapshot. Run from beside Expanded/. No model fitting."""
from lookup import *
if not __debug__:raise ValueError('Enable checks')
a=root/'stage2a';b=root/'stage2b';c=root/'stage2c'
for path in [a,b,c,audit]:path.mkdir(exist_ok=True)
s=readtab('station_directory.csv').set_index('code')
old=readtab('inventory.csv')
rst=json.load(open(inp/'rstgcn_stations_zones_mapping.json'))
zone_mapping = {
    "NE": "NER"
}
rst = {
    station: zone_mapping.get(zone, zone)
    for station, zone in rst.items()
}
conf=s.zone_pair_review.eq('True')|s.duplicate_ref.eq('True')|(s.index.isin(rst)&s.zone.ne(s.index.map(rst)))
prior=pd.read_csv(inp/'stations.csv',keep_default_na=False).set_index('station_code')
conf.loc[conf.index.intersection(prior.index)] |=prior.has_reference_zone_disagreement
profiles=readtab('profiles.csv').set_index('train')
tt=json.load(open(audit/'timetable_codes.json'))
def key(t,k):return t+'|'+aliases.get(k,k)
pub={key(t,k) for t,(p,w) in tt.items() for k in p}
work={key(t,k) for t,(p,w) in tt.items() for k in w}
types=pd.read_csv(audit/'train_types.csv',dtype=str,keep_default_na=False)
tm=types.set_index(types.train_no+'|'+types.date).train_type
extra={'BAKK','DUGA','SWKE'}
B1=pd.Timestamp('2026-01-01',tz='Asia/Kolkata');B2=pd.Timestamp('2026-01-16',tz='Asia/Kolkata')
origin=pd.Timestamp('2025-12-01')
def assign_identifiers(f):
 day_offset=(pd.to_datetime(f.date)-origin).dt.days
 assert day_offset.between(0, 99).all()
 reconstructed_seq=f.reconstructed_seq.dropna()
 assert reconstructed_seq.between(0, 999).all()
 f['journey_key']=f.train_no.astype('int64')*100+day_offset
 assert f.groupby('journey_key')['journey_id'].nunique().eq(1).all()
 assert f.groupby('journey_id')['journey_key'].nunique().eq(1).all()
 f['event_key']=f.journey_key*1000+f.reconstructed_seq
 assert not f.event_key.dropna().duplicated().any()
 return f
def prepare(path,orig):
 f=pd.read_parquet(path).reset_index(drop=True)
 if orig:
  R=pd.read_parquet(base/'original/routes_reconstructed.parquet',columns=['station_code','date','train_no','raw_csv_row_index','train_type','distance_km'])
  for k in ['station_code','date','train_no','raw_csv_row_index']: assert R[k].equals(f[k])
  f['distance_km']=R.distance_km;f['train_type']=R.train_type
  f['in_scope']=f.pass_A04;f['candidate']=f.eligible_destination
 f['journey_id']=f.train_no.astype(str)+'|'+f.date.astype(str)
 if not orig:f['train_type']=f.journey_id.map(tm)
 normalize_train_type(f)
 f['station_key']=canon(f.station_code)
 add_weather_mapping_valid(f, station_col='station_code')
 f['original_zone']=f.railway_zone
 f['alias_update']=f.station_code.isin(set(aliases)|extra)
 f.loc[f.alias_update,'railway_zone']='NR'
 f.loc[f.alias_update,'in_scope']=True
 conflict=f.station_key.map(conf).eq(True) if not orig else ~f.pass_A07
 f['zone_conflict']=conflict
 f['delhi_ncr']=f.station_key.map(s.delhi_ncr).eq('True')
 i=f.reconstructed_seq;z=f.sch_arrival_ist;t=f.reported_at_ist;actual=f.reliable_act_arrival_ist
 hard=f.dq_flags.str.contains(r'(?:^|;)(?:non_monotonic_distance|non_monotonic_actual_arrival|non_monotonic_scheduled_arrival|report_before_act_arrival)(?:;|$)',na=False)&i.notna()
 hard=hard.groupby(f.journey_id).transform('max')
 eq=z.notna()&z.eq(f.sch_departure_ist)&~f.is_origin&~f.is_terminal
 pp=f.train_no+'|'+f.station_key
 dated=f.train_no.map(profiles.start).fillna('9999-12-31').le(f.date)&f.train_no.map(profiles.end).fillna('0000-01-01').ge(f.date)
 has_ptt=f.train_no.isin({tn for tn,(p,w) in tt.items() if p})&dated
 public=pp.isin(pub)&has_ptt
 inferred=eq&has_ptt&~public&pp.isin(work)
 f['timetable_status']=np.select([inferred.fillna(False).to_numpy(bool),(eq&public).fillna(False).to_numpy(bool),eq.fillna(False).to_numpy(bool),public.to_numpy(bool),has_ptt.to_numpy(bool)],['inferred_pass_through','equal_time_public','equal_time_unresolved','public','absent_from_profile'],'no_dated_profile')
 rules=[i.notna(),i.gt(1),i.lt(f.last_seq),f.in_scope,f.halt_class.eq('confirmed_scheduled_halt')&f.reported.eq(1),actual.notna()&z.notna()&t.ge(actual),~conflict,~f.dq_flags.str.contains(r'(?:^|;)duplicate_shadow_(?:schedule|seq)_conflict(?:;|$)',na=False),~hard,~eq|public]
 f['prior_failure']=f.first_failure;f['prior_candidate']=f.candidate
 f['first_failure']='';surv=np.ones(len(f),bool)
 for j,passed in enumerate(rules,1):
  ok=passed.fillna(False).to_numpy(bool);f['pass_A%02d'%j]=ok
  f.loc[surv&~ok,'first_failure']='A%02d'%j;surv&=ok
 f['eligible_destination']=surv
 diff=f.eligible_destination.ne(f.candidate)&~f.alias_update&~eq
 if diff.any():raise ValueError(f[diff][['train_no','station_code','dq_flags','first_failure','prior_failure']].head().to_string())
 desc=f[i.notna()].sort_values(['journey_id','reconstructed_seq'],ascending=False)
 assert not desc.duplicated(['journey_id','reconstructed_seq']).any()
 g=desc.journey_id
 w=desc.reported_at_ist.where(desc.reported.eq(1)&desc.reliable_act_arrival_ist.le(desc.reported_at_ist))
 available=w.groupby(g).cummin().groupby(g).ffill().groupby(g).shift()
 f['earliest_downstream_report']=available.reindex(f.index)
 f['stale']=f.eligible_destination&f.earliest_downstream_report.le(t)
 f['eligible_trigger']=f.eligible_destination&~f.stale
 assert not (f.eligible_destination&(f.is_origin|f.is_terminal|inferred)).any()
 f['observation_id']=f.journey_id+'|'+f.station_code+'|'+f.original_seq.astype('Int64').astype('string').fillna('NA')
 assert f.observation_id.is_unique
 assign_identifiers(f)
 cols='observation_id event_key journey_key journey_id train_no date train_type train_type_normalized raw_csv_row_index original_seq reconstructed_seq last_seq station_code station_key weather_mapping_valid original_zone railway_zone delhi_ncr in_scope zone_conflict is_origin is_terminal halt_class reported sch_arrival_ist sch_departure_ist reliable_act_arrival_ist reported_at_ist distance_km dq_flags timetable_status prior_failure prior_candidate alias_update first_failure earliest_downstream_report stale eligible_trigger eligible_destination'.split()+['pass_A%02d'%j for j in range(1,11)]
 for k in ['sch_arrival_ist','sch_departure_ist','reliable_act_arrival_ist','reported_at_ist','earliest_downstream_report']:f[k]=f[k].astype('datetime64[us, Asia/Kolkata]')
 return f[cols]
def pairs(f,tag):
 save(f,a/(tag+'.parquet'))
 x=f[f.eligible_trigger];y=f[f.eligible_destination]
 ix=x[['journey_key','reconstructed_seq']].reset_index().merge(y[['journey_key','reconstructed_seq']].reset_index(),on='journey_key')
 ix=ix[ix.reconstructed_seq_x<ix.reconstructed_seq_y]
 l=ix.index_x.values;r=ix.index_y.values
 valid=f.reported_at_ist.array[l]<f.reliable_act_arrival_ist.array[r]
 reject=pd.DataFrame({'trigger_key':f.event_key.array[l[~valid]],'destination_key':f.event_key.array[r[~valid]]})
 save(reject,audit/('rejected_'+tag+'.parquet'))
 l=l[valid];r=r[valid]
 d=pd.DataFrame({'journey_key':f.journey_key.values[l],'t':f.reported_at_ist.array[l],'end':f.reported_at_ist.array[r],'x':l,'y':r})
 j=d.groupby('journey_key').agg(first_t=('t','min'),last_t=('end','max'),samples=('x','size'),triggers=('x','nunique'),outcomes=('y','nunique'))
 j['split']=np.select([j.last_t<B1,(j.first_t>=B1)&(j.last_t<B2),j.first_t>=B2],['train','validation','test'],'boundary_quarantine')
 j['journey_id']=f.drop_duplicates('journey_key').set_index('journey_key').journey_id
 j['train_no']=j.journey_id.str[:5]
 assert j.journey_id.is_unique
 if len(l):
  m=f.event_key.to_numpy(dtype='int64',na_value=-1)
  pairs=pd.DataFrame({'sample_id':m[l]*1000+m[r]%1000,'trigger_key':m[l],'destination_key':m[r],'journey_key':d.journey_key,'split':d.journey_key.map(j.split)})
  assert pairs.sample_id.is_unique and pairs.split.notna().all()
  save(pairs.sort_values(['split','sample_id']),b/(tag+'.parquet'))
 print(tag,len(f),len(l),len(reject),f.alias_update.sum(),flush=True)
 return j.reset_index()
if __name__=='__main__':
 result=[]
 seen_journeys=set();seen_journey_ids=set();seen_events=set();seen_obs=set();seen_samples=set()
 for ix,path in enumerate([base/'original/observation_eligibility.parquet',*sorted((base/'screen').glob('*.parquet'))]):
  tag='legacy' if ix==0 else path.stem
  f=prepare(path,ix==0)
  jk=set(f.journey_key.unique());jid=set(f.journey_id.unique())
  ek=set(f.event_key.dropna().astype('int64'));oid=set(f.observation_id)
  assert not (seen_journeys&jk) and not (seen_journey_ids&jid)
  assert not (seen_events&ek) and not (seen_obs&oid)
  seen_journeys|=jk;seen_journey_ids|=jid;seen_events|=ek;seen_obs|=oid
  result.append(pairs(f,tag))
  if (b/(tag+'.parquet')).exists():
   sid=set(pd.read_parquet(b/(tag+'.parquet'),columns=['sample_id']).sample_id)
   assert not (seen_samples&sid)
   seen_samples|=sid
 j=pd.concat(result,ignore_index=True)
 assert j.journey_key.is_unique and j.journey_id.is_unique
 assert len(seen_samples)==int(j.samples.sum())
 save(j,c/'journeys.parquet')
 print(j.groupby('split').agg({'journey_id':'size','train_no':'nunique','samples':'sum','triggers':'sum','outcomes':'sum'}))
