from pathlib import Path
import pandas as pd, numpy as np
root=Path(__file__).resolve().parents[1];O=root/'coverage'
d=pd.read_parquet(O/'journey_screen.parquet')
w=pd.read_parquet(O/'trigger_weather_keys.parquet')
p=pd.read_parquet(O/'pair_support.parquet')
assert d.index.is_unique and w.j.nunique()==len(d) and w.j.map(d.split).eq(w.split).all()
assert d.samples.sort_index().equals(w.groupby('j').downstream_pairs.sum().sort_index())
starts=[pd.Timestamp(t,tz='Asia/Kolkata').value for t in ['2026-01-01','2026-01-16']]
def bucket(t):return int(t>=starts[0])+int(t>=starts[1])
checked=0;count=0
for f in [root/'original/observation_eligibility.parquet',*sorted((root/'screen').glob('*.parquet'))]:
 z=pd.read_parquet(f).rename(columns={'eligible_trigger':'trigger','eligible_destination':'candidate'})
 a=z[z.candidate].sort_values(['train_no','date','reconstructed_seq'])
 assert not a.is_origin.any() and not a.is_terminal.any()
 if 'in_scope' in a:assert a.in_scope.all()
 assert (a.reported_at_ist>=a.reliable_act_arrival_ist).all()
 assert not a.duplicated(['train_no','date','reconstructed_seq']).any()
 ids=(a.train_no+'|'+a.date).values
 if not len(ids):continue
 times=a.reported_at_ist.astype('datetime64[ns, Asia/Kolkata]').astype('int64').values
 arr=a.reliable_act_arrival_ist.astype('datetime64[ns, Asia/Kolkata]').astype('int64').values
 valid=a.trigger.to_numpy(dtype=bool)
 changes=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1,len(ids)]
 for start,stop in zip(changes[:-1],changes[1:]):
  key=ids[start]
  t=times[start:stop];ar=arr[start:stop]
  mask=np.triu((t[:,None]<ar[None,:])&valid[start:stop,None],1)
  n=int(mask.sum())
  if not n:assert key not in d.index;continue
  row=d.loc[key]
  tx=t[mask.any(1)];ty=t[mask.any(0)]
  assert n==row.samples and len(tx)==row.distinct_triggers and len(ty)==row.outcomes,(key,n,len(tx),len(ty),row,t,ar,valid[start:stop])
  assert tx.min()==row['first'].value and ty.max()==row['last'].value
  i,j=bucket(tx.min()),bucket(ty.max())
  assert row.split==(['train','validation','test'][i] if i==j else 'boundary_quarantine')
  checked+=1;count+=n
assert len(d)==checked and d.samples.sum()==count
print('Independent triangular matrix count:',count,'pairs in',checked,'whole journeys. Split boundaries, unique endpoint counts and trigger weights agree.')
s=pd.read_csv(O/'inventory.csv',dtype={'train':str})
assert s.train.is_unique
assert s.loc[s.train=='12004','matched_training_pairs'].item()==21
assert s.loc[s.train=='12004','training_pairs'].item()==624
print('Measured denominators:',s.winter_timetable.sum(),'winter trains and',s.timetable_pairs.sum(),'scheduled ordered station pairs.')
print('Statuses:',s.roster_check.value_counts().to_dict())
print('Distinct trigger keys',len(w),'of which',len(w[w.split!='boundary_quarantine']),'outside quarantine')
