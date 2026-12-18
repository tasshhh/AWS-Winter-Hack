from pathlib import Path
import numpy as np,pandas as pd,json,re,zipfile,gzip
root=Path(__file__).resolve().parents[1];I=root/'inputs'; O=root/'coverage'
def csv(f):return pd.read_csv(f,keep_default_na=False,dtype=str)
def std(s):return s.str.upper().str.strip().str.replace('[^A-Z]','',regex=True)
a=csv(next(I.glob('Railway*csv'))).rename(columns={'Station Code':'code','Station Name':'name','District':'district','State':'state','Zone':'zone'})
b=csv(I/'stations_final.csv').rename(columns={'sttncode':'code','sttnname':'name','railway':'zone'})
nt=pd.read_parquet(O/'PTT.parquet')
old=csv(I/'stations.csv').set_index('station_code')
a.code=a.code.str.strip(); b.code=b.code.str.strip()
dups=set(a.code[a.code.duplicated(False)])
a=a.drop_duplicates('code',keep=False).set_index('code');b=b.set_index('code')
p=nt.drop_duplicates('code').set_index('code')
for z in [a,b,p]:z['zone']=z.zone.str.strip().replace('',np.nan)
s=pd.DataFrame(index=sorted(set(a.index)|set(b.index)|set(p.index)|set(old.index)))
for k in ['name','district','state','zone']:
 s[k]=a[k].combine_first(b[k])
 if k in p:s[k]=s[k].combine_first(p[k])
s['zone']=s.zone.fillna(old.railway_zone).fillna('UNKNOWN')
s['zone_pair_review']=((a.zone.notna()&b.zone.notna()&a.zone.ne(b.zone))|(p.zone.notna()&s.zone.ne(p.zone))) .reindex(s.index,fill_value=False)
s['duplicate_ref']=s.index.isin(dups)
for k in ['lat','lon']:
 u=pd.to_numeric(b[k],errors='coerce');s[k]=u.where(u>0).combine_first(p[k].where(p[k]>0)).combine_first(pd.to_numeric(old['ref_'+k],errors='coerce'))
state=std(s.state);dist=std(s.district)
s['delhi_ncr']=state.eq('DELHI')|(state.eq('HARYANA')&dist.isin('FARIDABAD GURUGRAM GURGAON NUH MEWAT ROHTAK SONEPAT SONIPAT REWARI JHAJJAR JHAJJHAR PANIPAT PALWAL BHIWANI CHARKHIDADRI MAHENDRAGARH JIND KARNAL'.split()))|(state.eq('UTTARPRADESH')&dist.isin('MEERUT GHAZIABAD GAUTAMBUDHNAGAR GAUTAMBUDDHANAGAR BULANDSHAHR BULANDSHAR BAGHPAT HAPUR SHAMLI MUZAFFARNAGAR'.split()))|(state.eq('RAJASTHAN')&dist.isin('ALWAR BHARATPUR DEEG KOTPUTLIBEHROR KHAIRTHALTIJARA'.split()))
s['v21_ncr']=old.delhi_ncr
s['manual_only']=s.v21_ncr.eq('True')&~s.delhi_ncr
s.loc[s.manual_only&s.district.isna(),'delhi_ncr']=True
s['NR']=s.zone.eq('NR');s['NCR']=s.zone.eq('NCR')
s['in_scope']=s.NR|s.NCR|s.delhi_ncr
s['prior_scope']=old.in_scope;s.index.name='code'
s.to_csv(O/'station_directory.csv')
print('manual differences',s[s.v21_ncr.notna()&s.v21_ncr.ne(s.delhi_ncr.astype(str))][['name','district','state','delhi_ncr','v21_ncr']].to_string()[:1300])
print('change',s[s.prior_scope.notna()&s.prior_scope.ne(s.in_scope.astype(str))].index.tolist())
pro=csv(O/'profiles.csv').set_index('train')
dates=pd.date_range('2025-12-01','2026-01-31')
def calendar(start,end,mask,dates):
 count=0;days=[]
 for d in dates:
  x=d.date().isoformat()
  if start<=x<=end and mask[d.weekday()]=='1':days.append(x)
 return days
pro['dates']=[calendar(t.start,t.end,t.mask,dates) for t in pro.itertuples()]
pro['days']=pro.dates.str.len()
pro['public']=(pro.days>0)&~pro.type.isin(['PEXP','TRST'])&(pro.n.astype(int)>0)
q=nt[nt.train.isin(pro[pro.public].index)].copy()
q=q.join(s[['NR','NCR','delhi_ncr','in_scope','zone_pair_review']],on='code')
q['mid']=q.position.gt(0)&(q.position<q.train.map(pro.n.astype(int))-1)
q['eligible_geo']=q.mid&q.in_scope
ro=q[q.in_scope].groupby('train').agg(NR=('NR','sum'),NCR=('NCR','sum'),Delhi_NCR=('delhi_ncr','sum'),scope_calls=('code','size'),first=('code','first'),last=('code','last'),intermediate=('eligible_geo','sum'),review=('zone_pair_review','sum'))
ro=ro.join(pro.drop(columns='dates'))
meta=json.load(open(I/'catalog.json'))
hf={Path(z['rfilename']).stem for z in meta['siblings'] if z['rfilename'].endswith('.csv')}
local=csv(I/'trains.csv').set_index('train_no')
ro['file_available']=ro.index.isin(hf);ro['original']=ro.index.isin(local.index)
ro['train_pairs']=ro.index.map(local.train.astype(int)).fillna(0).astype(int)
ro['structural']=ro.intermediate.ge(2)
ro['scheduled_pairs']=ro.intermediate*(ro.intermediate-1)//2
ro.to_csv(O/'winter_roster.csv')
print('ROSTER',len(ro),ro.days.sum(),ro.structural.sum(),ro.original.sum(),ro.file_available.sum(),ro[ro.structural].file_available.sum(),q[q.in_scope].code.nunique())
q[q.train.isin(ro.index)].to_parquet(O/'winter_routes.parquet',index=False)
pro.loc[ro.index,'dates'].explode().rename('origin_date').reset_index().to_parquet(O/'scheduled_runs.parquet',index=False)
q[q.in_scope&~q.mid].groupby('train').size()
print(ro.groupby(['structural','file_available','original']).size())
