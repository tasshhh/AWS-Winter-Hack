import tarfile,json,datetime as dt,zipfile,pandas as pd,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
I=root/'inputs';O=root/'coverage'
def day(s):
 try:return dt.datetime.strptime(s.strip(),'%d-%b-%Y').date().isoformat()
 except:return ''
records=[];pt=[]
with tarfile.open(I/'indianrailways-gtfs.tar.gz') as tf:
 for m in tf:
  if '/cache-data/' not in m.name or '/searches/' in m.name or not m.name.endswith('.json'):continue
  p=((json.load(tf.extractfile(m)) or {}).get('pd') or {}).get('trainServiceProfile')
  if not p: continue
  t=p['trainNo'];r=p.get('vTrainServiceSchedulePTT') or []
  records.append([t,p.get('trainName'),p.get('trainType'),p.get('source'),p.get('destination'),day(p.get('validFrom')),day(p.get('validTo')),p.get('daysOfRunFromSourceNumeric'),len(r)])
  for k,s in enumerate(r):pt.append((t,k,s['station'],s.get('stationName'),s.get('zone'),s.get('lattitude'),s.get('longitude'),s.get('pttArrivalDayCount'),s.get('pttArrivalTimeHHMM'),s.get('pttDepartureDayCount'),s.get('pttDepartureTimeHHMM')))
p=pd.DataFrame(records,columns='train name type origin terminal start end mask n'.split())
print(p.shape,p.train.nunique(),p['mask'].value_counts().head(),p[['start','end']].eq('').sum(),p.n.eq(0).sum(),p[p.train=='12004'])
p.to_csv(O/'profiles.csv',index=False)
s=pd.DataFrame(pt,columns='train position code name zone lat lon arrival_day arrival_time departure_day departure_time'.split())
for k in ['lat','lon']:s[k]=pd.to_numeric(s[k],errors='coerce')
s.to_parquet(O/'PTT.parquet',index=False)
print(s.zone.value_counts(),s.code.nunique())
