from pathlib import Path
import numpy as np,pandas as pd,json,re,zipfile,gzip,hashlib
root=Path(__file__).resolve().parents[1];I=root/'inputs'; O=root/'coverage'
def csv(f):return pd.read_csv(f,keep_default_na=False,dtype=str)
for r in csv(I/'checks.csv').itertuples():
 if r.input.startswith(('pjay_hist/','pjay_curr/','ntes_gtfs_2026_08/','ntes_cache_2025_11/','railgrid_2026_12/')) and 'data-sources' not in r.input:
  f=I/r.input if r.input.startswith(('pjay','ntes_gtfs')) else I/Path(r.input).name
  assert hashlib.sha256(f.read_bytes()).hexdigest()==r.sha256,f
s=pd.read_csv(O/'station_directory.csv',keep_default_na=False).set_index('code')
scope=set(s.index[s.in_scope]);w=csv(O/'winter_roster.csv').set_index('train')
nt=pd.read_parquet(O/'winter_routes.parquet')
ref=set(nt[nt.in_scope].code)
cat={Path(k['rfilename']).stem for k in json.load(open(I/'catalog.json'))['siblings'] if k['rfilename'].endswith('.csv')}
table={}; stops={}
for label,folder,start,end in [('winter_observed','pjay_hist','2025-12-01','2026-01-31'),('dec26_observed','pjay_curr','2026-12-01','2026-12-13')]:
 rows=[]
 for f in sorted((I/folder).glob('*.parquet')):
  d=pd.read_parquet(f,columns=['train_number','start_date','station_code','actual_arrival','seq','status'])
  d=d[d.start_date.astype(str).between(start,end)&d.station_code.isin(scope)&d.actual_arrival.notna()]
  rows.append(d[['train_number','station_code','start_date']])
 z=pd.concat(rows,ignore_index=True)
 table[label]=z.groupby('train_number').start_date.nunique();stops[label]=set(z.station_code)
 z.groupby(['train_number','station_code']).start_date.nunique().rename('days_with_arrival').reset_index().to_parquet(O/(label+'.parquet'),index=False)
 print(label,len(z),len(table[label]),len(stops[label]))
with zipfile.ZipFile(I/'ntes_gtfs_2026_08/gtfs.zip') as f:
 trips=csv(f.open('trips.txt'));cal=csv(f.open('calendar.txt'))
 geos=csv(f.open('stops.txt')).set_index('stop_id')
 calls=csv(f.open('stop_times.txt'))
cal=cal[cal.start_date.le('20261231')&cal.end_date.ge('20261201')]
cal=cal[cal.iloc[:,1:8].eq('1').any(axis=1)]
g=calls[calls.trip_id.isin(trips[trips.service_id.isin(cal.service_id)].trip_id)&calls.stop_id.isin(scope)]
table['dec26_gtfs']=g.groupby('trip_id').stop_id.nunique();stops['dec26_gtfs']=set(g.stop_id)
running=json.load(open(I/'train-running-days.json'))['records']
with gzip.open(I/'routes.json.gz') as f: rr=json.load(f)
rg={t:[z['code'] for z in v if z['code'] in scope] for t,v in rr.items() if running.get(t,{}).get('train_status')=='ACTIVE'}
table['active_railgrid']=pd.Series({t:len(set(v)) for t,v in rg.items() if v});stops['active_railgrid']={x for v in rg.values() for x in v}
df=pd.DataFrame(table).reindex(sorted(set(w.index).union(*[set(x.index) for x in table.values()]))).fillna(0).astype(int)
df.index.name='train'
df['winter_timetable']=df.index.isin(w.index);df['file_available']=df.index.isin(cat)
df['original']=df.index.isin(csv(I/'trains.csv').train_no)
df.to_csv(O/'union.csv');df[~df.winter_timetable].to_csv(O/'additional.csv')
print(df.shape,df.gt(0).sum(),len(df[df.file_available&~df.winter_timetable]))
wx=s[s.in_scope].copy();wx['winter_ptt']=wx.index.isin(ref)
for a,b in stops.items():wx[a]=wx.index.isin(b)
pt=nt.drop_duplicates('code').set_index('code')
for k,field in [('lat','stop_lat'),('lon','stop_lon')]:
 wx[k]=pd.to_numeric(wx[k],errors='coerce')
 wx['ptt_'+k]=pt[k]
 wx['gtfs_'+k]=pd.to_numeric(geos[field],errors='coerce')
 wx[k]=wx[k].fillna(wx['ptt_'+k]).fillna(wx['gtfs_'+k])
def distance(x,y):return 12742*np.arcsin(np.sqrt(np.sin(np.radians(x-wx.lat)/2)**2+np.cos(np.radians(x))*np.cos(np.radians(wx.lat))*np.sin(np.radians(y-wx.lon)/2)**2))
wx['coord_gap_km']=pd.concat([distance(wx.ptt_lat,wx.ptt_lon),distance(wx.gtfs_lat,wx.gtfs_lon)],axis=1).max(axis=1)
wx['coord_review']=wx.zone_pair_review|wx.duplicate_ref|~wx.lat.between(24,36)|~wx.lon.between(71,85)|wx.coord_gap_km.gt(5)
wx['any_service']=wx[['winter_ptt',*stops]].any(axis=1)
wx['grid_lat']=(wx.lat*4).round()/4;wx['grid_lon']=(wx.lon*4).round()/4
wx.to_csv(O/'weather_stations.csv')
print(wx[['winter_ptt',*stops,'coord_review','any_service']].sum())
print(wx[wx.coord_review&wx.winter_ptt].index.tolist()[:40])
