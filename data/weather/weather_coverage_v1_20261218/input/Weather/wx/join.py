from get import *
import json
a=pd.read_parquet('../out/reported.parquet')
a['utc']=a.report_ist.dt.tz_convert('UTC')
a['hour']=a.utc.dt.floor('h')
a['pair']=(a.next_act_arrival_ist>a.report_ist)&(a.next_seq>a.seq)
a=a[['date','train_no','seq','station_code','utc','hour','pair']].copy()
assert not a.duplicated(['date','train_no','seq','station_code']).any()
w=pd.read_csv('cache/iem.csv',na_values='M')
w['obs']=pd.to_datetime(w.valid,utc=True)
assert not w.duplicated(['station','obs']).any()
w['vis_m']=pd.to_numeric(w.metar.str.extract(r'\b(?:\d{3}|VRB)\d{2,3}(?:G\d+)?(?:KT|K|T)\s+(?:\d{3}V\d{3}\s+)?(\d{4})\b')[0])
w['cavok']=w.metar.str.contains(' CAVOK ')
assert (w.vis_m.notna()|w.cavok).all()
w.to_parquet('observations.parquet',index=False)
def winter(t):return t.dt.tz_convert('Asia/Kolkata').dt.strftime('%Y-%m').isin(['2025-12','2026-01'])
old=pd.read_parquet('../out/weather.parquet')
new=w.merge(old[['station','valid']],how='left',indicator=True)
print('reports total, winter, new total, new winter',len(w),winter(w.obs).sum(),sum(new._merge=='left_only'),sum((new._merge=='left_only')&winter(new.obs)))
print(w[winter(w.obs)].groupby('station').size())
links=[]
for k,r in w.groupby('station').first().iterrows():
 x,y=np.radians(s.latitude),np.radians(r.lat)
 km=12742*np.arcsin(np.sqrt(np.sin((x-y)/2)**2+np.cos(x)*np.cos(y)*np.sin(np.radians(s.longitude-r.lon)/2)**2))
 links.append(pd.DataFrame(dict(station_code=s.station_code,station=k,km=km)))
l=pd.concat(links).query('km<=30').sort_values('km')
l.to_csv('within30.csv',index=False)
z=pd.merge_asof(a.merge(l).sort_values('utc'),w.sort_values('obs'),by='station',left_on='utc',right_on='obs',tolerance=pd.Timedelta('90min'),direction='backward')
z=z.dropna(subset=['obs']).sort_values('km').drop_duplicates(['date','train_no','seq','station_code'])
print('within radius',a.station_code.isin(l.station_code).sum(),'observed',len(z),'pairs',z.pair.sum(),'stations',z.station_code.nunique(),'below1km',sum(z.vis_m<1000),'1000m',sum(z.vis_m==1000))
print(z.station.value_counts())
a=a.merge(z[['date','train_no','seq','station_code','station','km','obs','vis_m','wxcodes','cavok']],how='left',validate='1:1')
for kind in ['era5','gfs_seamless']:
 era=kind=='era5'
 coords=s[['latitude','longitude']].copy()
 if era:coords=(coords*4).round()/4
 coords=coords.drop_duplicates().reset_index(drop=True)
 key=kind+'_id'
 coords[key]=coords.index
 m=s[['latitude','longitude']].copy()
 if era:m=(m*4).round()/4
 m['station_code']=s.station_code
 a=a.merge(m.merge(coords)[['station_code',key]],validate='m:1')
 frames=[]
 for n in range(0,len(coords),30):
  p=Path(f'cache/{kind}{n}.json')
  assert p.exists(),p
  data=json.loads(p.read_text())
  if isinstance(data,dict):data=[data]
  assert len(data)==len(coords.iloc[n:n+30])
  for i,d in enumerate(data,n):
   h=pd.DataFrame(d['hourly'])
   h['hour']=pd.to_datetime(h.pop('time'),utc=True)
   h[key]=i
   coords.loc[i,['returned_lat','returned_lon']]=[d['latitude'],d['longitude']]
   frames.append(h)
 g=pd.concat(frames).rename(columns={'visibility':'gfs_vis_m'})
 print(kind,len(g),g.isna().sum().to_dict())
 coords.to_csv(kind+'_points.csv',index=False)
 g.to_parquet(kind+'.parquet',index=False)
 a=a.merge(g,how='left',on=[key,'hour'],validate='m:1')
assert len(a)==64679
print(a.count(), 'winter reports',winter(a.utc).sum(),'stations',a.station_code.nunique())
print('paired observations',pd.crosstab(a.vis_m.dropna()<1000,a.gfs_vis_m.dropna()<1000))
print('gfs low',sum(a.gfs_vis_m<1000),'pairs',sum(a.pair))
print('distinct station x hour checks')
b=a.dropna(subset=['vis_m','gfs_vis_m']).sort_values('utc').drop_duplicates(['station_code','hour'])
print(pd.crosstab(b.vis_m<1000,b.gfs_vis_m<1000))
a.to_parquet('weather_by_report.parquet',index=False)
