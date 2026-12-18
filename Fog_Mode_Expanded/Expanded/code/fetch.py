from pathlib import Path
import hashlib,requests,csv,concurrent.futures as cf,time
root=Path(__file__).resolve().parents[1]/'inputs'
def get(r):
 key=r['input'];dest=root/key
 if key.startswith('pjay_hist/') or key.startswith('pjay_curr/'):
  d=dest.stem
  cfg='data' if key.startswith('pjay_curr/') else '2025-02-08_2026-02-07'
  url=f'https://huggingface.co/datasets/pjay-in/indian-railways-delays/resolve/6a0c261774b710db3fe2287701ccfce67466f54f/{cfg}/{d[:4]}/{d[5:7]}/{d}.parquet'
 elif key=='ntes_gtfs_2026_08/gtfs.zip':url='https://raw.githubusercontent.com/Neo2308/indianrailways-gtfs/b340b7048e99c18330ad333e8210d61161ac7a43/gtfs/gtfs.zip'
 else:return
 dest.parent.mkdir(exist_ok=True)
 for j in range(3):
  try:
   if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==r['sha256']:return
   res=requests.get(url,timeout=40);res.raise_for_status()
   assert hashlib.sha256(res.content).hexdigest()==r['sha256']
   dest.write_bytes(res.content);print(key,'OK',flush=True);return
  except Exception as e:
   if j==2: print('error',key,type(e).__name__,str(e)[:60],flush=True)
   else:time.sleep(2+j)
with cf.ThreadPoolExecutor(8) as pool:list(pool.map(get,csv.DictReader(open(root/'checks.csv'))))
