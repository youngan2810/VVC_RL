"""Explicitly authorized Test adapters; never called by training/selection."""
from pathlib import Path
import hashlib, json, time
import numpy as np
from .config import FB, W, H, atomic_json, digest, canonical, VALIDATION_SELECTION
from .data import DETECTOR_ID, label_columns
from .locked.data import VideoCatalog, ASSETS
TEST_PROTOCOL = {**VALIDATION_SELECTION, 'schema': 'd51-held-out-test-ap/1', 'split': 'test',
                 'videos': 30, 'cap': 'all 150 pairs <= 1.02*min(target_bits,QPA_bits)',
                 'test_used': True, 'selection_permitted': False}
def prepared_test_clip(input_root,cache,video,frames,detector, *, authorized=False):
    if not authorized: raise PermissionError('Test is not authorized')
    split='test'
    catalog=VideoCatalog(input_root,mode='mini',seed=20261111)
    if split != 'test' or video not in catalog.selected[split]:raise ValueError('Video is not in the locked permitted split')
    source=catalog.source(video)
    cache_contract={'video':video,'split':split,'mov':digest(source),'frames':frames,'start':0,'detector':DETECTOR_ID,'preprocessing':catalog.lock['preprocessing']}
    key=hashlib.sha256(canonical(cache_contract).encode()).hexdigest()
    folder=Path(cache)/key;folder.mkdir(parents=True,exist_ok=True);yuv=folder/'source.yuv';meta=folder/'cache.json'
    if meta.exists():
        m=json.loads(meta.read_text())
        if m.get('contract')!=cache_contract or yuv.stat().st_size!=frames*FB or digest(yuv)!=m['source_sha256'] or digest(folder/'boxes.json')!=m['boxes_sha256']:raise ValueError('Source/teacher cache corrupted or incompatible')
        boxes=json.loads((folder/'boxes.json').read_text())
        if len(boxes)!=frames:raise ValueError('Source teacher cache POC count mismatch')
        return yuv,boxes,key
    started=time.perf_counter()
    if catalog.prepare(video,yuv,frames)!=frames:raise ValueError('Locked source window shorter than required')
    preprocess_seconds=time.perf_counter()-started;started=time.perf_counter()
    raw=np.memmap(yuv,dtype=np.uint8,mode='r',shape=(frames,FB))
    try:boxes=[detector(raw[p]).tolist() for p in range(frames)]
    finally:raw._mmap.close()
    atomic_json(folder/'boxes.json',boxes)
    source_detector_seconds=time.perf_counter()-started
    atomic_json(meta,{'contract':cache_contract,'video':video,'split':split,'source_sha256':digest(yuv),'boxes_sha256':digest(folder/'boxes.json'),'frames':frames,'detector':DETECTOR_ID,
      'timing':{'preprocess_seconds':preprocess_seconds,'source_detector_ms_per_frame':source_detector_seconds*1000/frames,'source_detector_timing_note':'Includes conversion/inference/host transfer; cached runs reuse these measurements'}})
    return yuv,boxes,key


def test_ground_truth(input_root,frames, *, authorized=False):
    if not authorized: raise PermissionError('Test is not authorized')
    split='test'
    """Authenticate the original annotation file, then select only the locked split.

    Missing/all-null labels are unknown, not negative examples. Object-annotated
    frames with no cars ARE negatives. No interpolation or Test result import.
    """
    import pandas as pd
    from .config import TRAINING_REWARD_PROTOCOL
    task_protocol=TEST_PROTOCOL
    lock=json.loads((ASSETS/'dataset_lock.json').read_text(encoding='utf8'))
    protocol=lock['annotation_protocol']
    expected=VALIDATION_SELECTION['annotation_sha256']
    if (protocol['source_file_sha256']!=expected or not protocol['manual_qa_confirmed']
            or protocol['annotation_fps_assumption']!=5 or protocol['bbox_coordinate_mode']!='display'):
        raise ValueError('Unsupported GT annotation mapping')
    paths=sorted(p for p in Path(input_root).rglob('mot_labels.parquet') if digest(p)==expected)
    if not paths:raise FileNotFoundError('Add Driving Video with Object Tracking including the locked mot_labels.parquet; teacher boxes/Test SAFE are not authenticated task GT')
    df=pd.read_parquet(paths[0])
    if any(x is not None for x in df.index.names):df=df.reset_index()
    if 'box2d' in df.columns:
        def parse(x):
            if isinstance(x,dict):return x
            if x is None or (isinstance(x,float) and np.isnan(x)):return {}
            return json.loads(x) if isinstance(x,str) else dict(x)
        b=pd.json_normalize(df['box2d'].map(parse));b.index=df.index
        df=df.drop(columns=['box2d']).join(b.add_prefix('box2d.'))
    cols=label_columns(df)
    ids=VideoCatalog(input_root,mode='mini',seed=20261111).selected[split]
    if len(ids)!=30:raise ValueError('GT selection differs from locked split size')
    vids=df[cols['video']].astype(str).str.extract(r'([0-9a-f]{8}-[0-9a-f]{8})',expand=False)
    df=df.loc[vids.isin(ids)].copy();df['_vid']=vids.loc[df.index]
    records={x['video_id']:x for x in lock['video_records']}
    result={}
    for vi,vid in enumerate(ids):
        rows=[]
        for index,group in df[df['_vid']==vid].groupby(cols['frame'],dropna=False):
            if pd.isna(index) or float(index)!=int(index) or int(index)<0:raise ValueError('Malformed GT frame index')
            poc=int(index)*6
            if poc>=frames:continue
            objects=[]
            for _,row in group.iterrows():
                box=[row[cols[k]] for k in ('x1','y1','x2','y2')];category=row[cols['category']]
                missing=[pd.isna(x) for x in box]
                if pd.isna(category) and all(missing):continue
                if pd.isna(category) or any(missing):raise ValueError('Malformed nonempty annotation')
                box=np.asarray(box,float)
                if not np.isfinite(box).all() or box[2]<=box[0] or box[3]<=box[1]:raise ValueError('Invalid GT box')
                objects.append((str(category),box))
            if not objects:continue
            dw,dh=records[vid]['display_size'];cars=[]
            for category,box in objects:
                if category!='car':continue
                box=box*np.array([W/dw,H/dh,W/dw,H/dh])
                box[[0,2]]=np.clip(box[[0,2]],0,W);box[[1,3]]=np.clip(box[[1,3]],0,H)
                if box[2]<=box[0] or box[3]<=box[1]:raise ValueError('Car box outside display')
                if box.tolist() in cars:raise ValueError('Duplicate car annotation')
                cars.append(box.tolist())
            rows.append(dict(image_id=20000000+vi*100000+poc+1,video_id=vid,poc=poc,boxes=cars))
        if len(rows)<min(10,len(range(0,frames,6))):raise ValueError('Insufficient explicit '+split+' labels: '+vid)
        rows=sorted(rows,key=lambda x:x['poc'])
        if not any(x['boxes'] for x in rows):raise ValueError('No car GT in '+split+' video: '+vid)
        result[vid]={'protocol':task_protocol,'frames':rows,'gt_sha256':hashlib.sha256(canonical(rows).encode()).hexdigest()}
    return result
