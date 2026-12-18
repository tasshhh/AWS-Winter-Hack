import pandas as pd, numpy as np, requests, time, concurrent.futures as cf
from pathlib import Path
from urllib.parse import urlencode
s=pd.read_csv('../out/stations.csv',keep_default_na=False)
def fetch(name,url):
 p=Path('cache/'+name)
 if p.exists():return
 for i in range(3):
  try:
   r=requests.get(url,timeout=70);print(r.text[:180] if not r.ok else '',flush=True);r.raise_for_status()
   if name.endswith('json'):r.json()
   assert len(r.content)>100 and not r.text.startswith('<')
   p.write_bytes(r.content);Path(str(p)+'.url').write_text(url);print(name,len(r.content),flush=True);return
  except Exception as e:print(name,str(e)[:80],flush=True);time.sleep(3*(i+1))
def grid(kind):
 coords=s[['latitude','longitude']].copy()
 if kind=='era5':coords=(coords*4).round()/4
 coords=coords.drop_duplicates()
 for n in range(0,len(coords),30):
  c=coords.iloc[n:n+30]
  args={k:','.join(c[k].astype(str)) for k in c}
  era=kind=='era5'
  args.update(start_date='2025-11-30',end_date='2026-02-02',hourly='temperature_2m,dew_point_2m,relative_humidity_2m,wind_speed_10m,precipitation' if era else 'visibility',models=kind,cell_selection='nearest')
  fetch(kind+str(n)+'.json','https://'+('archive-api.open-meteo.com/v1/archive?' if era else 'historical-forecast-api.open-meteo.com/v1/forecast?')+urlencode(args,safe=','))
  time.sleep(1)
def stations():
 ids='VIAG VIAH VIAL VIAR VIBN VIBY VICG VIDD VIDN VIDP VIJU VIJP VILD VILK VIMB VIND VIPT VISM VISP VEGK VEBN'.split()
 fetch('iem.csv','https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?'+urlencode({'station':ids,'data':['vsby','wxcodes','tmpc','dwpc','sknt','metar']},doseq=True)+'&year1=2025&month1=11&day1=30&year2=2026&month2=2&day2=3&tz=Etc%2FUTC&format=onlycomma&latlon=yes&elev=no&missing=M&trace=T&direct=no&report_type=3&report_type=4')
if __name__=='__main__':
 with cf.ThreadPoolExecutor(3) as ex:
  ex.submit(stations);ex.submit(grid,'era5');ex.submit(grid,'gfs_seamless')
