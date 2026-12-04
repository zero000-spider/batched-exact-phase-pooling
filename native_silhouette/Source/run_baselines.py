from __future__ import annotations
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import sys, json, csv, time, hashlib, ast, platform
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'deps'))
import numpy as np
import cv2, mahotas, psutil, scipy, sklearn
from PIL import Image
from skimage.measure import find_contours
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from threadpoolctl import threadpool_limits

OUT=Path(os.environ['JEI_SHAPE_OUTPUT']).resolve()
BASE=Path(os.environ['JEI_CORE_RELEASE']).resolve()
ARCHIVE=Path(os.environ['JEI_MPEG7_ARCHIVE']).resolve()
INPUT=Path(os.environ['JEI_MPEG7_INPUTS']).resolve()
SOURCE=BASE/'work/eippv_extension/project/rocket_mpeg7_confirm.py'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(name, value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def writer(name, rows):
    rows=list(rows)
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'prepared.npz').exists(): return
    # Freeze choices before viewing any new test performance.
    protocol=dict(date='2026-11-30',code_sha256=sha(__file__),archive_sha256=sha(ARCHIVE),
      points=100,mask_size=128,radius=60,max_boundary_radius=58,degree=8,
      sc=dict(angular_bins=12,radial_bins=4,inner_radius=.2,outer_radius=2.,iterations=3,
        rotation_invariant=True,classifier='1NN',bending_energy_weight=.3,image_weight=0,
        pair_direction='test-to-train',tie='first training index',seed=23),
      alpha_grid=[.1,1,10,100,1000],fold_seed=20261116,folds=3,
      hole_rule='filled largest external polygon; discard interior holes',
      disk_rule='start max boundary radius 58; shrink by 0.9 until every foreground pixel is within radius 60 of raster centroid; no labels used',
      timings='all 700 test queries once; separate train-only repeated timing probe',
      limitation='native 2D input; independent supplemental table only; not original Holm family',
      no_test_tuning=True)
    dump('locked_protocol.json',protocol)
    # Recover original raw radii and original split with production function bodies.
    tree=ast.parse(SOURCE.read_text(encoding='utf-8'))
    fns=[]
    for n in tree.body:
        if isinstance(n,ast.FunctionDef) and n.name in ['contours','resample','split_shapes']:
            n.decorator_list=[];fns.append(n)
    ns=dict(np=np,Path=Path,Counter=Counter,ZipFile=ZipFile,Image=Image,BytesIO=BytesIO,
      find_contours=find_contours,train_test_split=train_test_split,file_digest=hashlib.file_digest,
      ARCHIVE=ARCHIVE,SHA256='331b197caf51b0a3cfd76852aeec46b1fb839fa9374b2a7302754cb92fe0680c',
      PUBLIC_SHA256='ce8d87409d1b87b07352ebf6e0eafb8884bea6e4027cb7a23c228e7a3685bd0d')
    exec(compile(ast.fix_missing_locations(ast.Module(body=fns,type_ignores=[])),str(SOURCE),'exec'),ns)
    raw, labels=ns['contours'](ARCHIVE)
    tr,te=ns['split_shapes'](raw,labels)
    for n in [32,64]:
        with np.load(INPUT/f'input_mpeg7_{n}.npz') as z:
            assert np.array_equal(z['object_ids'],te)
            assert np.array_equal(z['truth'],labels[te])
            assert np.array_equal(z['labels'],labels[tr])
            assert np.array_equal(z['train'],ns['resample'](raw[tr],n,0.))
            assert np.array_equal(z['views'][0],ns['resample'](raw[te],n,0.))
    points=[]; masks=[]; meta=[]; preprocess=[]
    with ZipFile(ARCHIVE) as z:
        members=[]
        for m in sorted(z.namelist()):
            name,sep,idx=Path(m).stem.rpartition('-')
            if sep and idx.isdigit() and m.lower().endswith('.gif'): members.append(m)
        for oid,m in enumerate(members):
            t=time.perf_counter()
            pix=np.asarray(Image.open(BytesIO(z.read(m))).convert('L'))
            border=np.r_[pix[0],pix[-1],pix[:,0],pix[:,-1]]
            fg=~(pix>127) if np.median(border)>127 else pix>127
            bs=find_contours(np.pad(fg,1),.5)
            xy=max(bs,key=lambda a:abs(np.dot(a[:-1,0],a[1:,1])-np.dot(a[:-1,1],a[1:,0])))
            assert np.array_equal(xy[0],xy[-1])
            arclen=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
            p=np.column_stack([np.interp(np.linspace(0,arclen[-1],100,endpoint=False),arclen,xy[:,a]) for a in (1,0)])
            p-=p.mean(0)
            mean_dist=np.linalg.norm(p[:,None,:]-p[None,:,:],axis=2).mean()
            sc=(p/mean_dist).astype(np.float32).reshape(-1,1,2)
            # Filled polygon coordinates normalized by area centroid, with margin.
            mom=cv2.moments(p.astype(np.float32).reshape(-1,1,2))
            assert mom['m00']>0
            center=np.array([mom['m10']/mom['m00'],mom['m01']/mom['m00']])
            q=p-center
            unit=q/np.linalg.norm(q,axis=1).max()
            for shrink in range(20):
                q=unit*(58*.9**shrink)+63.5
                mask=np.zeros((128,128),np.uint8)
                cv2.fillPoly(mask,[np.rint(q).astype(np.int32)],1)
                cm=np.array(mahotas.center_of_mass(mask))
                rows,cols=np.where(mask)
                outside=int(np.sum((rows-cm[0])**2+(cols-cm[1])**2>60**2))
                if outside==0: break
            assert outside==0 and mask.sum()>0
            points.append(sc);masks.append(mask)
            sec=time.perf_counter()-t;preprocess.append(sec)
            meta.append(dict(object_id=oid,member=m,label=labels[oid],split='train' if oid in set(tr) else 'test',
              source_sha256=hashlib.sha256(z.read(m)).hexdigest(),pixels=int(fg.sum()),mask_pixels=int(mask.sum()),
              excluded_by_zernike_disk=outside,disk_shrink_steps=shrink,preprocess_seconds=sec))
    np.savez_compressed(OUT/'prepared.npz',points=np.array(points),masks=np.array(masks),labels=labels,train_ids=tr,test_ids=te)
    writer('对象与划分清单.csv',meta)
    dump('environment.json',dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
      cv2=cv2.__version__,mahotas=mahotas.__version__,numpy=np.__version__,scipy=scipy.__version__,
      sklearn=sklearn.__version__,threads=1,physical_memory=psutil.virtual_memory().total,
      affinity=psutil.Process().cpu_affinity(),cpu_count=psutil.cpu_count(),
      preparation_seconds=sum(preprocess),split_exact_replay=True,failures=0))
    print('PREPARED 1400 objects; split and frozen arrays replay exactly',flush=True)

def zernike():
    cv2.setNumThreads(1)
    with np.load(OUT/'prepared.npz') as z:
        masks=z['masks'];y=z['labels'];tr=z['train_ids'];te=z['test_ids']
    t=time.perf_counter();features=np.array([mahotas.features.zernike_moments(m,60,degree=8) for m in masks]);sec=time.perf_counter()-t
    assert np.isfinite(features).all()
    # Reuse exactly the main 32-point train duplicate groups/folds.
    with np.load(INPUT/'input_mpeg7_32.npz') as z:
        groups=np.array([hashlib.sha256(r.tobytes()).hexdigest() for r in z['train']])
    folds=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=20261116).split(features[tr],y[tr],groups))
    totals=np.zeros(5);alphas=[.1,1,10,100,1000];cv=[]
    with threadpool_limits(limits=1):
        for fi,(a,b) in enumerate(folds):
            assert not set(groups[a])&set(groups[b])
            scaler=StandardScaler().fit(features[tr[a]])
            for ai,alpha in enumerate(alphas):
                model=RidgeClassifier(alpha=alpha).fit(scaler.transform(features[tr[a]]),y[tr[a]])
                count=int(np.sum(model.predict(scaler.transform(features[tr[b]]))==y[tr[b]]));totals[ai]+=count
                cv.append(dict(fold=fi,alpha=alpha,correct=count,total=len(b)))
        selected=alphas[int(np.argmax(totals))]
        scaler=StandardScaler().fit(features[tr]);model=RidgeClassifier(alpha=selected).fit(scaler.transform(features[tr]),y[tr])
        pred=model.predict(scaler.transform(features[te]))
    np.savez_compressed(OUT/'zernike_results.npz',features=features,predictions=pred,truth=y[te],object_ids=te,train_ids=tr)
    writer('Zernike训练内交叉验证.csv',cv)
    writer('Zernike逐对象预测.csv',[dict(object_id=int(i),truth=t,prediction=p,correct=int(t==p)) for i,t,p in zip(te,y[te],pred)])
    # Timing probe uses training objects only, independent from accuracy evaluation.
    timings=[];batch=masks[tr[:64]]
    for _ in range(5): mahotas.features.zernike_moments(batch[0],60,degree=8)
    rng=np.random.default_rng(20261130)
    for rep in range(9):
        for idx in rng.permutation(64):
            start=time.perf_counter();f=mahotas.features.zernike_moments(batch[idx],60,degree=8)
            feature=time.perf_counter()-start
            start=time.perf_counter();model.predict(scaler.transform(f[None,:]));head=time.perf_counter()-start
            timings.append(dict(repeat=rep,train_index=int(idx),feature_seconds=feature,head_seconds=head,total_seconds=feature+head))
    writer('Zernike计时原始记录.csv',timings)
    summary=dict(method='Zernike',accuracy=accuracy_score(y[te],pred),macro_f1=f1_score(y[te],pred,average='macro'),
      correct=int((pred==y[te]).sum()),total=700,feature_dim=int(features.shape[1]),selected_alpha=selected,
      cv_correct=totals.tolist(),feature_total_seconds=sec,
      timing_median_seconds=float(np.median([r['feature_seconds'] for r in timings])),
      timing_p95_seconds=float(np.quantile([r['feature_seconds'] for r in timings],.95)),rss_bytes=psutil.Process().memory_info().rss)
    dump('zernike_summary.json',summary);print(json.dumps(summary),flush=True)

def extractor():
    sc=cv2.createShapeContextDistanceExtractor(12,4,.2,2.,3)
    sc.setRotationInvariant(True)
    return sc

_data=None
def init_worker():
    global _data
    cv2.setNumThreads(1);cv2.setRNGSeed(23)
    z=np.load(OUT/'prepared.npz');_data=(z['points'],z['train_ids'],z['test_ids'])

def query_row(slot):
    points,tr,te=_data;sc=extractor();start=time.perf_counter();d=np.empty(len(tr),np.float32)
    for j,oid in enumerate(tr): d[j]=sc.computeDistance(points[te[slot]],points[oid])
    assert np.isfinite(d).all() and np.all(d>=0)
    # Durable per-row output makes interrupted execution resumable, not selective.
    np.save(OUT/'sc_rows'/f'{slot:04d}.npy',d)
    info=dict(slot=slot,object_id=int(te[slot]),seconds=time.perf_counter()-start,rss=psutil.Process().memory_info().rss)
    (OUT/'sc_rows'/f'{slot:04d}.json').write_text(json.dumps(info),encoding='utf-8')
    return info

def shape():
    cv2.setNumThreads(1)
    (OUT/'sc_rows').mkdir(exist_ok=True)
    # Fixed configuration; synthetic identity check before any test metrics.
    z=np.load(OUT/'prepared.npz');points=z['points'];tr=z['train_ids'];te=z['test_ids'];labels=z['labels']
    sc=extractor();probe=[]
    for j in range(5):
        t=time.perf_counter();d=sc.computeDistance(points[tr[j]],points[tr[j]]);probe.append(dict(distance=float(d),seconds=time.perf_counter()-t))
    dump('sc_identity_probe.json',probe)
    print('SC identity/time probe '+json.dumps(probe),flush=True)
    tasks=[]
    for i in range(700):
        p=OUT/'sc_rows'/f'{i:04d}.npy';j=p.with_suffix('.json')
        try:
            if p.exists() and j.exists() and np.load(p).shape==(700,) and np.isfinite(np.load(p)).all():continue
        except (OSError,ValueError):pass
        tasks.append(i)
    with ProcessPoolExecutor(max_workers=12,initializer=init_worker) as pool:
        futures=[pool.submit(query_row,i) for i in tasks]
        done=700-len(tasks)
        for f in as_completed(futures):
            info=f.result();done+=1
            if done%10==0: print(f'SC {done}/700 last query {info["seconds"]:.2f}s',flush=True)
    distances=np.stack([np.load(OUT/'sc_rows'/f'{i:04d}.npy') for i in range(700)])
    nearest=np.argmin(distances,axis=1);pred=labels[tr[nearest]]
    np.savez_compressed(OUT/'shape_context_results.npz',distances=distances,predictions=pred,truth=labels[te],object_ids=te,train_ids=tr,nearest_train_ids=tr[nearest])
    writer('ShapeContext逐对象预测.csv',[dict(object_id=int(i),truth=t,prediction=p,correct=int(t==p),nearest_train_id=int(nn),distance=float(d)) for i,t,p,nn,d in zip(te,labels[te],pred,tr[nearest],distances[np.arange(700),nearest])])
    times=[json.loads((OUT/'sc_rows'/f'{i:04d}.json').read_text()) for i in range(700)]
    writer('ShapeContext全库检索计时.csv',times)
    summary=dict(method='ShapeContext',accuracy=accuracy_score(labels[te],pred),macro_f1=f1_score(labels[te],pred,average='macro'),correct=int(np.sum(pred==labels[te])),total=700,
      pair_count=490000,query_median_seconds=float(np.median([r['seconds'] for r in times])),query_p95_seconds=float(np.quantile([r['seconds'] for r in times],.95)),
      concurrent_processes=12,max_worker_rss=max(r['rss'] for r in times))
    dump('shape_context_summary.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='prepare':prepare()
    elif mode=='zernike':zernike()
    elif mode=='shape':shape()
