from pathlib import Path
import pandas as pd,numpy as np,json,tarfile,gzip,csv,re
root = Path(__file__).resolve().parents[1]
# The repository and the standalone archive use different source layouts.
repo_source = root.parent.parent / 'Fog_Mode_Expanded' / 'Expanded'
base = root.parent / 'Expanded'
if root.parent.name == 'V2.2' and repo_source.is_dir():
    base = repo_source
inp=base/'inputs';cov=base/'coverage';audit=root/'review'
aliases=dict(JAIC='KCJ',GUGD='JAIS',MKDM='MFL',SWPS='BANI',MBLP='NHH',MABM='AKJ',ASBS='WGJ',THWM='FTG',MSKT='KTHU',SFM='SFMU')
def canon(x):return x.replace(aliases)
def readtab(name):return pd.read_csv(cov/name,dtype=str,keep_default_na=False)
def save(d,path):d.to_parquet(path,compression='zstd',compression_level=5,index=False)
def lookup():
 profiles=readtab('profiles.csv').set_index('train');tt={}
 with tarfile.open(inp/'indianrailways-gtfs.tar.gz') as tf:
  for m in tf:
   if not m.isfile() or '/cache-data/' not in m.name or '/searches/' in m.name or not m.name.endswith('.json'):continue
   z=((json.load(tf.extractfile(m)) or {}).get('pd') or {}).get('trainServiceProfile')
   if not z:continue
   t=z['trainNo'];pk=z.get('vTrainServiceSchedulePTT') or [];wk=z.get('vTrainServiceScheduleWTT') or []
   tt[t]=[sorted(set(x['station'] for x in pk)),sorted(set(x['station'] for x in wk))]
 (audit/'timetable_codes.json').write_text(json.dumps(tt))
 # Keep original train type by run. Do not infer train types from future service schedules.
 rows=[]
 for path in sorted((base/'winter').glob('*.csv.gz')):
  with gzip.open(path,'rt',encoding='utf8',newline='') as f:
   d={}
   for v in csv.DictReader(f):d.setdefault(v['date'],v['train_type'])
   rows.extend((path.name[:5],k,v) for k,v in d.items())
 pd.DataFrame(rows,columns=['train_no','date','train_type']).to_csv(audit/'train_types.csv',index=False)
if __name__=='__main__':lookup()
