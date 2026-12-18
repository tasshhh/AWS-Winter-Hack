from get import *
import json
w=pd.read_parquet('observations.parquet')
c=w.groupby('station')[['lat','lon']].first()
url='https://historical-forecast-api.open-meteo.com/v1/forecast?latitude='+','.join(c.lat.astype(str))+'&longitude='+','.join(c.lon.astype(str))+'&start_date=2025-11-30&end_date=2026-02-02&hourly=visibility&models=gfs_seamless&cell_selection=nearest'
fetch('airports.json',url)
fetch('test.json','https://archive-api.open-meteo.com/v1/archive?latitude=28.5&longitude=77.25&start_date=2025-12-01&end_date=2026-01-31&hourly=visibility&models=era5')
print('ERA5 probe nonmissing',pd.DataFrame(json.load(open('cache/test.json'))['hourly']).visibility.count())
f=[]
for code,d in zip(c.index,json.load(open('cache/airports.json')),strict=True):
 g=pd.DataFrame(d['hourly']);g['obs']=pd.to_datetime(g.time,utc=True);g['station']=code;f.append(g)
z=w.merge(pd.concat(f),on=['station','obs'],validate='1:1').dropna(subset=['vis_m','visibility'])
z=z[z.obs.dt.tz_convert('Asia/Kolkata').dt.strftime('%Y-%m').isin(['2025-12','2026-01'])]
z[['station','obs','vis_m','visibility']].rename(columns={'visibility':'gfs_vis_m'}).to_csv('airport_check.csv',index=False)
print('airport exact hours',len(z),z.station.nunique(),z.visibility.min(),(z.vis_m<1000).sum(),(z.visibility<1000).sum(),((z.vis_m<1000)&(z.visibility<1000)).sum())
print(pd.crosstab(z.station,z.vis_m<1000))
old=pd.read_parquet('../out/joined.parquet')
d=old.merge(w[['station','valid','vis_m']],on=['station','valid'],how='left')
print('old joins,missing,original low,corrected low,exactly 1000',len(d),d.vis_m.isna().sum(),sum(d.visibility_m<1000),sum(d.vis_m<1000),sum(d.vis_m==1000))
