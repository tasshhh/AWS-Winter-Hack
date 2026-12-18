"""Checkpoint the winter rows only from each train CSV in the pinned snapshot."""
from pathlib import Path
import csv,hashlib,json,requests,threading,time,concurrent.futures as cf,gzip,random,sys
root=Path(__file__).resolve().parents[1];I=root/'inputs';O=root/'coverage';dest=root/'winter'
dest.mkdir(exist_ok=True)
ro=list(csv.DictReader(open(O/'winter_roster.csv')))
todo=[r['train'] for r in sorted(ro,key=lambda r:(r['structural']!='True',int(r['NR'])>0,-int(r['NCR']),-int(r['Delhi_NCR']))) if r['file_available']=='True' and r['original']=='False']
if (O/'additional.csv').exists():todo+= [r['train'] for r in csv.DictReader(open(O/'additional.csv')) if r['file_available']=='True']
paths={Path(x['rfilename']).stem:x['rfilename'] for x in json.load(open(I/'catalog.json'))['siblings'] if x['rfilename'].endswith('.csv')}
local=threading.local()
def collect(t):
 f=dest/(t+'.csv.gz');log=dest/(t+'.json')
 if f.exists() and log.exists():return
 if not hasattr(local,'s'):local.s=requests.Session()
 for attempt in range(3):
  try:
   url='https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs/resolve/d131017ee61b65681a1908025b93813169e8fb8f/'+paths[t]
   with local.s.get(url,timeout=(12,55),stream=True) as r:
    if r.status_code==429:time.sleep(min(90,int(r.headers.get('retry-after','30'))));continue
    r.raise_for_status();assert r.status_code==200
    h=hashlib.sha256();n=0;size=0
    with gzip.open(f.with_suffix('.part'),'wb',compresslevel=2) as w:
     buffer=b''
     for chunk in r.iter_content(524288):
      h.update(chunk);size+=len(chunk)
      lines=(buffer+chunk).split(b'\n');buffer=lines.pop()
      for line in lines:
       if line.startswith(b'date,train_no,'):w.write(line+b'\n')
       elif line.startswith((b'2025-12-',b'2026-01-')):
        assert line[11:16].decode()==t
        n+=1;w.write(line+b'\n')
     if buffer.startswith((b'2025-12-',b'2026-01-')):n+=1;w.write(buffer+b'\n')
    with gzip.open(f.with_suffix('.part')) as test:assert test.readline().startswith(b'date,train_no,')
    f.with_suffix('.part').replace(f)
    log.write_text(json.dumps(dict(train=t,rows=n,bytes=size,sha256=h.hexdigest(),winter_sha256=hashlib.sha256(f.read_bytes()).hexdigest())))
    print(t,n,size,flush=True);return
  except Exception as e:
   print('retry',t,attempt,type(e).__name__,str(e)[:25],flush=True)
   if attempt<2:time.sleep(1+random.random()*2)
with cf.ThreadPoolExecutor(20) as pool:list(pool.map(collect,todo))
