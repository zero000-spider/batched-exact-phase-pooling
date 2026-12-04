"""Check archived predictions, shape retrieval and timing reductions without raw images."""
from pathlib import Path
import json,csv
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))
def close(a,b):return abs(float(a)-float(b))<1e-9
def main():
 out={'mode':'saved evidence recomputation; no training or acquisition','groups':{}}
 for sub in ['evidence_chain_strict','modern_baselines_stability/raw','shared_threshold_study/replay','eth80_multiview']:
  configs=predictions=0
  for p in sorted((ROOT/'outputs'/sub).glob('*.npz')):
   if not p.with_suffix('.json').exists():continue
   z=np.load(p);j=json.loads(p.with_suffix('.json').read_text(encoding='utf-8'));v=z['predictions'];y=z['truth']
   if sub=='eth80_multiview':
    assert close(np.mean(v==y),j['accuracy']) and close(np.mean(v[:,1:]!=v[:,:1]),j['flip']),p.name
   else:
    mask=z['object_ids']!=1279 if 'mpeg7' in p.name else np.ones(len(z['object_ids']),bool)
    ja=j.get('accuracy_pct',float(j.get('accuracy',0))*100);jf=j.get('flip_pct',float(j.get('flip',0))*100)
    # Worker metadata can describe all 700. Published primary summaries apply the common 699 mask.
    assert any(close(np.mean(v[1:,m]==y[m])*100,ja) and close(np.mean(v[1:,m]!=v[:1,m])*100,jf) for m in [mask,np.ones(len(mask),bool)]),p.name
   configs+=1;predictions+=v.size
  out['groups'][sub]={'configurations':configs,'prediction_values':int(predictions),'metrics_match':True}
 timing_rows=0
 for name in ['feature_timings','end_to_end_timings','synthetic_scaling','training_backend_pilots']:
  for x in read(ROOT/f'outputs/shared_threshold_study/{name}.csv'):
   t=json.loads(x['raw_ms']);assert close(np.median(t),x['median_ms'])
   if 'q25_ms' in x:assert close(np.quantile(t,.25),x['q25_ms']) and close(np.quantile(t,.75),x['q75_ms'])
   timing_rows+=1
 out['timing_rows']=timing_rows
 base=ROOT/'native_silhouette/Results';meta=read(base/'对象与划分清单.csv');labels={int(x['object_id']):x['label'] for x in meta}
 z=np.load(base/'shape_context_results.npz');d=z['distances'];assert d.shape==(700,700) and np.isfinite(d).all() and (d>=0).all();nearest=z['train_ids'][np.argmin(d,axis=1)]
 np.testing.assert_array_equal(nearest,z['nearest_train_ids']);np.testing.assert_array_equal(np.array([labels[int(i)] for i in nearest]),z['predictions'])
 out['native']={}
 for method in ['shape_context','zernike','zernike_guard']:
  z=np.load(base/f'{method}_results.npz');result={}
  for n,m in [('699',z['object_ids']!=1279),('700',np.ones(700,bool))]:
   y=z['truth'][m];p=z['predictions'][m];classes=np.unique(y);f1=[]
   for c in classes:
    tp=np.sum((y==c)&(p==c));fp=np.sum((y!=c)&(p==c));fn=np.sum((y==c)&(p!=c));f1.append(float(2*tp/(2*tp+fp+fn)))
   result[n]={'n':len(y),'correct':int(np.sum(y==p)),'accuracy_pct':float(np.mean(y==p)*100),'macro_f1':float(np.mean(f1))}
  out['native'][method]=result
 assert [out['native'][m]['699']['correct'] for m in ['shape_context','zernike','zernike_guard']]==[504,453,460]
 dest=ROOT/'reproduced';dest.mkdir(exist_ok=True);(dest/'saved_results_verification.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
