import numpy as np
import pandas as pd
from reproduce import check_rows, clustered

CONDITIONS = ['clean', 'post', 'pre_unk', 'pre_mask']

def score(records, labels, dataset):
    check_rows(records, labels)
    assert np.isfinite(records[CONDITIONS]).all().all()
    frame = records.assign(y=records.id.map(labels))
    levels, effects = [], []
    for train, data in frame.groupby('train_kind', sort=False):
        for metric in ['acc','mae']:
            d = data.copy() if metric=='mae' else data[data.y!=0].copy()
            for name in CONDITIONS:
                d[name] = abs(d[name]-d.y) if metric=='mae' else 100.*((d[name]>0)==(d.y>0))
                per_seed = d.groupby('seed')[name].mean()
                levels.append(dict(dataset=dataset,train=train,metric=metric,condition=name,
                                   mean=per_seed.mean(),seed_sd=per_seed.std(),clips=d.id.nunique()))
            for left,right in [('post','pre_unk'),('post','pre_mask'),('pre_unk','pre_mask')]:
                d['difference'] = (d[left]-d[right])*(1 if metric=='acc' else -1)
                effects.append(dict(dataset=dataset,train=train,metric=metric,left=left,right=right,
                                    **clustered(d,'difference')))
    return levels, effects

