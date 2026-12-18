"""Additional trains only. Direct-pair feasibility and temporal screen, no training."""
from pathlib import Path
import pandas as pd,numpy as np,json,sys,hashlib
import stage1_reconstruct as r,stage2a_eligibility as a
root=Path(__file__).resolve().parents[1]; I=root/'inputs';O=root/'coverage';D=root/'winter';B=root/'screen';B.mkdir(exist_ok=True)
s=pd.read_csv(O/'station_directory.csv',keep_default_na=False).set_index('code')
old=pd.read_csv(I/'stations.csv',keep_default_na=False).set_index('station_code')
rst=json.load(open(I/'rstgcn_stations_zones_mapping.json'))
s['conflict']=s.zone_pair_review|s.duplicate_ref|(s.index.isin(rst)&s.zone.ne(s.index.map(rst)))
s.loc[s.index.intersection(old.index),'conflict'] |= old.has_reference_zone_disagreement
ptt=pd.read_parquet(O/'PTT.parquet')
public=set(ptt.train+'|'+ptt.code);covered=set(ptt.train)
def prepare(ts):
 rows=[]
 for t in ts:
  if not (D/(t+'.json')).exists():continue
  m=json.load(open(D/(t+'.json')))
  if not m['rows']:continue
  path=D/(t+'.csv.gz')
  assert hashlib.sha256(path.read_bytes()).hexdigest()==m['winter_sha256']
  d=pd.read_csv(path,dtype=r.STRING_COLS,keep_default_na=False,na_values=[''],low_memory=False)
  assert len(d)==m['rows'] and d.train_no.eq(t).all() and d.date.between('2025-12-01','2026-01-31').all()
  d=d.drop_duplicates().copy();d['raw_csv_row_index']=d.index
  rows.append(d)
 if not rows:return
 d=pd.concat(rows,ignore_index=True);d.station_code=d.station_code.str.strip().str.upper()
 for k in ['sch_arrival','sch_departure','act_arrival','act_departure']:
  d[k+'_ist']=r.parse_ist_datetime(d[k+'_date'],d[k])
 d['reported_at_ist']=pd.to_datetime(d.reported_at,format='ISO8601',errors='coerce',utc=True).dt.tz_convert('Asia/Kolkata')
 d['station_name']=d.station_code.map(s.name)
 d['railway_zone']=d.station_code.map(s.zone).fillna('UNKNOWN')
 d['is_nr_zone']=d.railway_zone.eq('NR')
 d['has_reference_zone_disagreement']=d.station_code.map(s.conflict).eq(True)
 d['in_scope']=d.station_code.map(s.in_scope).eq(True)
 clean,bad,_=r.classify_and_quarantine_duplicates(d)
 assert len(clean)+len(bad)==len(d)
 f,ch,_=r.reconstruct_route_sequences_and_audit(r.assign_halt_class_and_origins(clean))
 f,_,_=a.compute_eligibility_flags(f,a.extract_hard_journeys(ch))
 eq=f.sch_arrival_ist.eq(f.sch_departure_ist)&~f.is_origin&~f.is_terminal
 f['equal_time_review']=eq
 f['public_match']=(f.train_no+'|'+f.station_code).isin(public)
 f['available_profile']=f.train_no.isin(covered)
 f['candidate']=f.eligible_destination&(~eq|f.public_match)
 z=f[f.reconstructed_seq.notna()].sort_values(['journey_id','reconstructed_seq'],ascending=False)
 w=z.reported_at_ist.where(z.reported.eq(1)&z.reliable_act_arrival_ist.le(z.reported_at_ist))
 minimum=w.groupby(z.journey_id).cummin().groupby(z.journey_id).ffill().groupby(z.journey_id).shift()
 f['stale']=f.index.isin(z.index[minimum.le(z.reported_at_ist)])
 f['trigger']=f.candidate&~f.stale
 f['row_key']=f.train_no+'|'+f.raw_csv_row_index.astype(str)
 assert f.row_key.is_unique
 f['run_conflict']=f.journey_id.isin(set(bad.train_no+'_'+bad.date))
 return f
def screen(f,tag):
 cols='train_no date station_code original_seq reconstructed_seq last_seq halt_class railway_zone in_scope is_origin is_terminal reported sch_arrival_ist sch_departure_ist reliable_act_arrival_ist reported_at_ist lat lng distance_km dq_flags first_failure candidate stale trigger equal_time_review public_match available_profile run_conflict raw_csv_row_index'.split()
 f[cols].to_parquet(B/(tag+'.parquet'),index=False,compression='zstd')
def main():
 u=pd.read_csv(O/'union.csv',dtype={'train':str})
 todo=sorted(u[u.file_available&~u.original].train)
 for i in range(0,len(todo),60):
  ts=todo[i:i+60];tag=str(i//60).zfill(3)
  if (B/(tag+'.done')).exists():continue
  if not all((D/(t+'.json')).exists() for t in ts):print('incomplete',tag);continue
  f=prepare(ts)
  if f is not None:screen(f,tag)
  (B/(tag+'.done')).write_text('\n'.join(ts))
  print('done',tag,len(ts),len(f) if f is not None else 0,flush=True)
if __name__=='__main__':main()
