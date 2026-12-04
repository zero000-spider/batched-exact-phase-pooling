import os
from pathlib import Path
import hashlib,json,csv
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score,f1_score
from threadpoolctl import threadpool_limits

ROOT=Path(os.environ['JEI_SHAPE_OUTPUT']).resolve().parent
B=Path(os.environ['JEI_SHAPE_OUTPUT']).resolve()
z=np.load(B/'zernike_results.npz');prep=np.load(B/'prepared.npz');features=z['features'];tr=prep['train_ids'];te=prep['test_ids'];labels=prep['labels']
source=Path(os.environ['JEI_MPEG7_INPUTS']).resolve()/'input_mpeg7_32.npz'
groups=np.array([hashlib.sha256(r.tobytes()).hexdigest() for r in np.load(source)['train']])
scaler=StandardScaler().fit(features[tr]);fixed_keep=np.arange(2,25)
protocol=dict(date='2026-11-30',status='post-hoc numerical diagnostic; primary 25D results retained',
  reason='Z00=1/pi exactly; centered Z11=0 exactly. StandardScaler amplifies floating-point Z11 residuals.',
  removed_indices=[0,1],removed_orders=[[0,0],[1,1]],feature_dim=23,
  observed_training_std=features[tr].std(0)[:2].tolist(),scaler_scale=scaler.scale_[:2].tolist(),
  choice_basis='analytic moments and training values only; not selected by test accuracy',
  primary_result_sha256=hashlib.sha256((B/'zernike_results.npz').read_bytes()).hexdigest())
(B/'Zernike数值稳健对照协议.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
f=features[:,fixed_keep];alphas=[.1,1,10,100,1000];scores=np.zeros(5);cv=[]
with threadpool_limits(limits=1):
    for fi,(a,b) in enumerate(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=20261116).split(f[tr],labels[tr],groups)):
        s=StandardScaler().fit(f[tr[a]])
        for j,alpha in enumerate(alphas):
            model=RidgeClassifier(alpha=alpha).fit(s.transform(f[tr[a]]),labels[tr[a]])
            count=int(np.sum(model.predict(s.transform(f[tr[b]]))==labels[tr[b]]));scores[j]+=count
            cv.append(dict(fold=fi,alpha=alpha,correct=count,total=len(b)))
    alpha=alphas[int(np.argmax(scores))];s=StandardScaler().fit(f[tr]);model=RidgeClassifier(alpha=alpha).fit(s.transform(f[tr]),labels[tr]);pred=model.predict(s.transform(f[te]))
np.savez_compressed(B/'zernike_guard_results.npz',features=f,predictions=pred,truth=labels[te],object_ids=te,train_ids=tr)
rows=[dict(object_id=int(oid),truth=t,prediction=p,correct=int(t==p)) for oid,t,p in zip(te,labels[te],pred)]
for name,data in [('Zernike数值稳健对照逐对象预测.csv',rows),('Zernike数值稳健对照交叉验证.csv',cv)]:
    with (B/name).open('w',newline='',encoding='utf-8-sig') as out:
        w=csv.DictWriter(out,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
summary=dict(method='ZernikeGuard',accuracy=accuracy_score(labels[te],pred),macro_f1=f1_score(labels[te],pred,average='macro'),correct=int(np.sum(pred==labels[te])),total=700,feature_dim=23,selected_alpha=alpha,cv_correct=scores.tolist())
(B/'zernike_guard_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
assert hashlib.sha256((B/'zernike_results.npz').read_bytes()).hexdigest()==protocol['primary_result_sha256']
print(json.dumps(dict(summary=summary,protocol=protocol),indent=2))
