from pathlib import Path
import pandas as pd,numpy as np,zipfile,glob
root=Path(__file__).resolve().parents[1];I=root/'inputs';O=root/'coverage'
t=pd.read_csv(O/'coverage_by_train.csv',dtype={'train':str}).set_index('train')
s=pd.read_parquet(O/'winter_routes.parquet')
q=s[s.eligible_geo]
p=q[['train','code','position']].merge(q[['train','code','position']],on='train')
p=p[p.position_x<p.position_y].rename(columns={'code_x':'current','code_y':'destination'})
p=p.drop_duplicates(['train','current','destination']).set_index(['train','current','destination'])
h=pd.read_parquet(O/'pair_support.parquet')
p=p.join(h,how='left').fillna(0).astype(int)
p.to_parquet(O/'schedule_vs_history.parquet',compression='zstd')
print('schedule pairs',len(p),'train',sum(p.train>0),'validation and train',sum((p.train>0)&(p.validation>0)))
t['timetable_pairs']=p.groupby(level=0).size().reindex(t.index,fill_value=0)
t['matched_training_pairs']=p[p.train>0].groupby(level=0).size().reindex(t.index,fill_value=0)
t['matched_validation_and_training']=p[(p.train>0)&(p.validation>0)].groupby(level=0).size().reindex(t.index,fill_value=0)
t['roster_check']=np.select([~t.winter_timetable,t.timetable_pairs.eq(0),t.matched_training_pairs.eq(0),t.matched_training_pairs<t.timetable_pairs],['outside winter snapshot','fewer than two in-scope intermediate stops','no matched pair','partial'],'all scheduled pairs seen')
t.to_csv(O/'inventory.csv')
print(t.roster_check.value_counts());print('some val',sum(t.matched_validation_and_training>0))
print('structural counts',t[t.structural.eq(True)&(t.matched_training_pairs==0)].status.value_counts())
t[t.structural.eq(True)&(t.matched_training_pairs<t.timetable_pairs)].to_csv(O/'gaps.csv')
for c in ['NR','NCR','Delhi_NCR']:
 m=t[t[c].gt(0)&t.structural.eq(True)];print(c,len(m),sum(m.matched_training_pairs>0))
wx=pd.read_csv(O/'weather_scope.csv',keep_default_na=False).set_index('code')
for k in ['lat','lon','gtfs_lat','gtfs_lon','observed_lat','observed_lon','grid_lat','grid_lon','ptt_lat','ptt_lon']:wx[k]=pd.to_numeric(wx[k],errors='coerce')
for code in ['SRBH','KRKH']:
 r=wx.loc[code];assert abs(r.gtfs_lat-r.observed_lat)<.01 and abs(r.gtfs_lon-r.observed_lon)<.01
 wx.loc[code,['lat','lon','grid_lat','grid_lon','decision','coord_review']]=[r.gtfs_lat,r.gtfs_lon,round(r.gtfs_lat*4)/4,round(r.gtfs_lon*4)/4,'GTFS corroborated by observations',False]
for code in ['WLA']:
 r=wx.loc[code]
 assert len(set((round(x*4),round(y*4)) for x,y in [(r.observed_lat,r.observed_lon),(r.lat,r.lon),(r.gtfs_lat,r.gtfs_lon)]))==1
 wx.loc[code,['grid_lat','grid_lon','decision']]=[round(r.lat*4)/4,round(r.lon*4)/4,'same ERA5 cell across sources, point under review']
wx['grid_ok']=wx.grid_lat.notna()&wx.grid_lon.notna()
wx.to_csv(O/'weather_stations_final.csv')
ev=pd.read_parquet(O/'trigger_weather_keys.parquet')
assert not ev.duplicated(['train_no','date','reconstructed_seq','station_code']).any()
assert ev.groupby('j').split.nunique().max()==1
print('review',wx[~wx.grid_ok&wx.triggers.gt(0)].index,'triggers',wx[~wx.grid_ok].triggers.sum())
old=pd.read_csv(I/'era5_points.csv');gr=wx[wx.grid_ok].groupby(['grid_lat','grid_lon']).agg(triggers=('triggers','sum'),codes=('triggers','size')).reset_index().merge(old[['latitude','longitude','era5_id']],left_on=['grid_lat','grid_lon'],right_on=['latitude','longitude'],how='left').drop(columns=['latitude','longitude'])
gr.sort_values('triggers',ascending=False).to_csv(O/'weather_grids.csv',index=False)
print('all grids',len(gr),'missing',gr.era5_id.isna().sum(),'active grids',(gr.triggers>0).sum(),'active missing',(gr.triggers.gt(0)&gr.era5_id.isna()).sum())
print('total before',ev.downstream_pairs.sum())
print('days',ev.reported_at_ist.min(),ev.reported_at_ist.max())
print('12004',t.loc['12004',['matched_training_pairs','matched_validation_and_training']])
