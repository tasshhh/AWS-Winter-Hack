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
train_type_mapping={
    "MAIL/EXPRESS": "MEX",
    "SUPERFAST": "SUF",
    "EMU - DELHI": "EMU",
}
unresolved_weather_stations = ["CKLA", "SHGN"]
def canon(x):return x.replace(aliases)
def normalize_train_type(df):
 df["train_type_normalized"]=(
  df["train_type"]
  .str.strip()
  .str.upper()
  .replace(train_type_mapping)
 )
 return df
def load_authoritative_weather_mapping():
 repo_root = root.parent.parent
 candidates = [
  repo_root / 'data' / 'weather' / 'weather_coverage_v1_20261218' / 'output' / 'station_crosswalk.csv',
  cov / 'weather_stations_final.csv',
  repo_root / 'data' / 'weather' / 'weather_coverage_v1_20261218' / 'input' / 'Weather' / 'weather_stations_final.csv',
 ]
 for path in candidates:
  if path.is_file():
   tab = pd.read_csv(path, dtype=str, keep_default_na=False)
   if 'code' in tab.columns and 'grid_ok' in tab.columns:
    return tab.set_index('code')['grid_ok'].eq('True')
 return None
def add_weather_mapping_valid(df, station_col=None, authoritative=None):
 if station_col is None:
  station_col = "current_station_code" if "current_station_code" in df.columns else "station_code"
 fallback = ~df[station_col].isin(unresolved_weather_stations)
 if authoritative is None:
  authoritative = load_authoritative_weather_mapping()
 if authoritative is not None:
  keys = df["station_key"] if "station_key" in df.columns else canon(df[station_col])
  auth = keys.map(authoritative)
  df["weather_mapping_valid"] = auth.where(auth.notna(), fallback).astype(bool)
 else:
  df["weather_mapping_valid"] = fallback.astype(bool)
 return df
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
 # Keep original train type by run and append normalized category. Do not infer train types from future service schedules.
 rows=[]
 for path in sorted((base/'winter').glob('*.csv.gz')):
  with gzip.open(path,'rt',encoding='utf8',newline='') as f:
   d={}
   for v in csv.DictReader(f):d.setdefault(v['date'],v['train_type'])
   rows.extend((path.name[:5],k,v) for k,v in d.items())
 tt_df=pd.DataFrame(rows,columns=['train_no','date','train_type'])
 normalize_train_type(tt_df).to_csv(audit/'train_types.csv',index=False)
if __name__=='__main__':lookup()
