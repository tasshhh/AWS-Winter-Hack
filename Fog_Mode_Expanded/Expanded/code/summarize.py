from pathlib import Path
import pandas as pd, numpy as np,json
root=Path(__file__).resolve().parents[1]; O=root/'coverage'; I=root/'inputs'; D=root/'winter';B=root/'screen'
def read(file,key):return pd.read_csv(file,dtype={key:str}).set_index(key)
u=read(O/'union.csv','train'); old=read(I/'trains.csv','train_no')
win=read(O/'winter_roster.csv','train')
files=pd.DataFrame([json.load(open(f)) for f in sorted(D.glob('*.json'))]).set_index('train')
assert set(files.index)==set(u[u.file_available&~u.original].index)
files.to_csv(O/'retrieval.csv')
assert {t for f in B.glob('*.done') for t in f.read_text().splitlines()}==set(files.index)
def load_original():
 a=pd.read_parquet(root/'original/observation_eligibility.parquet')
 r=pd.read_parquet(root/'original/routes_reconstructed.parquet',columns=['lat','lng','station_code','raw_csv_row_index'])
 assert a.station_code.equals(r.station_code) and a.raw_csv_row_index.equals(r.raw_csv_row_index)
 a['candidate']=a.eligible_destination;a['trigger']=a.eligible_trigger
 a['lat']=r.lat;a['lng']=r.lng
 return a
b1,b2=[pd.Timestamp(x,tz='Asia/Kolkata') for x in ('2026-01-01','2026-01-16')]
events=[];runs=[];stats=[];pair_reports=[];locs=[];unknown=[]
def block(s,tag):
 s=s.reset_index(drop=True)
 s['j']=s.train_no+'|'+s.date
 stats.append(s.groupby('train_no').agg(rows=('date','size'),journeys=('date','nunique'),triggers=('trigger','sum'),destinations=('candidate','sum'),stale=('stale','sum')))
 locs.append(s[s.lat.between(22,36)&s.lng.between(70,86)].groupby(['station_code','train_no'])[['lat','lng']].median().reset_index())
 unknown.append(s[s.railway_zone.eq('UNKNOWN') & s.reconstructed_seq.notna()].groupby('station_code').size())
 k=s.loc[s.trigger,['j','reconstructed_seq','reported_at_ist']].copy()
 l=s.loc[s.candidate,['j','reconstructed_seq','reliable_act_arrival_ist','reported_at_ist']].copy()
 k['x']=k.index;l['y']=l.index
 # Verify that every retained trigger is fresh, including reports outside scope.
 z=s[s.reconstructed_seq.notna()].sort_values(['j','reconstructed_seq'],ascending=False)
 w=z.reported_at_ist.where(z.reported.eq(1)&z.reliable_act_arrival_ist.le(z.reported_at_ist))
 minimum=w.groupby(z.j).cummin().groupby(z.j).ffill().groupby(z.j).shift()
 assert not (minimum.le(z.reported_at_ist)&z.trigger).any()
 both=k.merge(l,on='j')
 good=both[(both.reconstructed_seq_x<both.reconstructed_seq_y)&(both.reported_at_ist_x<both.reliable_act_arrival_ist)]
 if good.empty:return
 assert (good.reliable_act_arrival_ist<=good.reported_at_ist_y).all()
 assert not good.duplicated(['x','y']).any()
 v=good.groupby('j').agg(first=('reported_at_ist_x','min'),last=('reported_at_ist_y','max'),samples=('x','size'),distinct_triggers=('x','nunique'),outcomes=('y','nunique'))
 v['split']=np.select([v['last']<b1,(v['first']>=b1)&(v['last']<b2),v['first']>=b2],['train','validation','test'],'boundary_quarantine')
 v['train']=v.index.str[:5];runs.append(v)
 e=s.loc[good.x.unique(),['j','train_no','date','station_code','reconstructed_seq','reported_at_ist']].copy()
 e['split']=e.j.map(v.split);e['source_batch']=tag
 e['downstream_pairs']=e.index.map(good.x.value_counts())
 events.append(e)
 h=pd.DataFrame({'train':good.x.map(s.train_no),'current':good.x.map(s.station_code),'destination':good.y.map(s.station_code),'split':good.j.map(v.split),'run':good.j})
 pair_reports.append(h.groupby(['train','current','destination','split']).run.nunique().unstack(fill_value=0))
block(load_original(),'V21')
for part in sorted(B.glob('*.parquet')):block(pd.read_parquet(part),part.stem)
v=pd.concat(runs);assert v.index.is_unique
v.to_parquet(O/'journey_screen.parquet',compression='zstd')
e=pd.concat(events,ignore_index=True)
e.to_parquet(O/'trigger_weather_keys.parquet',index=False,compression='zstd')
pairs=pd.concat(pair_reports).fillna(0).astype(int)
assert pairs.index.is_unique
pairs.to_parquet(O/'pair_support.parquet',compression='zstd')
tr=pd.concat(stats).join(v.groupby(['train','split']).samples.sum().unstack()).join(v.groupby(['train','split']).size().unstack().add_prefix('runs_')).fillna(0).astype(int)
assert tr.index.is_unique
for key in ['train','validation','test','boundary_quarantine']:
 assert old[key].eq(tr[key].reindex(old.index,fill_value=0)).all()
tr=tr.rename(columns={'train':'training_pairs','test':'test_pairs','validation':'validation_pairs'})
u=u.join(win[['NR','NCR','Delhi_NCR','intermediate','structural','days','origin','terminal']]).join(tr)
for k in tr:u[k]=u[k].fillna(0).astype(int)
u['status']=np.select([~u.file_available,u.rows.eq(0),u.training_pairs.gt(0),(u.test_pairs+u.validation_pairs+u.boundary_quarantine)>0],['no_source_file','no_retained_winter_rows','training_pair_candidate','no_training_pairs'],default='no_accepted_pair')
u.to_csv(O/'coverage_by_train.csv')
for label,t in [('union',u),('winter',u[u.winter_timetable]),('two',u[u.structural.eq(True)]),('observed',u[u.winter_observed.gt(0)]),('current',u[u.active_railgrid.gt(0)]),('no_NR',u[u.NR.eq(0)])]:
 print(label,len(t),t.status.value_counts().to_dict(),t.training_pairs.sum())
print(v.groupby('split').agg({'samples':'sum','train':'nunique','first':'size','distinct_triggers':'sum','outcomes':'sum'}))
print('unique triggers',len(e),'stations',e.station_code.nunique(),'train stations',e[e.split=='train'].station_code.nunique())
print('crosswalk',u[u.winter_timetable&u.training_pairs.gt(0)&~u.structural.eq(True)].shape)
pd.concat(unknown).groupby(level=0).sum().sort_values(ascending=False).rename('rows').to_csv(O/'unknown_sequenced.csv')
wx=read(O/'weather_stations.csv','code')
loc=pd.concat(locs).groupby('station_code')[['lat','lng']].median()
wx['observed_lat']=loc.lat;wx['observed_lon']=loc.lng
wx['triggers']=e.station_code.value_counts().reindex(wx.index,fill_value=0)
assert wx.triggers.sum()==len(e)
def km(x,y,u,v):return 12742*np.arcsin(np.sqrt(np.sin(np.radians(x-u)/2)**2+np.cos(np.radians(x))*np.cos(np.radians(u))*np.sin(np.radians(y-v)/2)**2))
gap=km(wx.lat,wx.lon,wx.observed_lat,wx.observed_lon)
wx['coord_review']|=gap.gt(5)
wx['decision']='station reference'
wx.loc[wx.coord_review,'decision']='needs review'
cor=wx.coord_review&gap.lt(1)&~wx.zone_pair_review&~wx.duplicate_ref&wx.lat.between(24,36)&wx.lon.between(71,85)
wx.loc[cor,'decision']='observations corroborate reference'
wx.loc[cor,'coord_review']=False
wx.loc[wx.coord_review,['grid_lat','grid_lon']]=np.nan
wx.sort_values('triggers',ascending=False).to_csv(O/'weather_scope.csv')
print('weather',wx.coord_review.sum(),wx[wx.coord_review].triggers.sum(),wx[wx.coord_review&wx.triggers.gt(0)].index.tolist(),e.reported_at_ist.min(),e.reported_at_ist.max())
print('12004',tr.loc['12004'].to_dict())
