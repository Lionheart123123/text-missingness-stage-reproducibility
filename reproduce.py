"""Reconstruct Table 2 from paired clip predictions and the two licensed MMSA files."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODELS = [('MOSI', name) for name in ('MRDF', 'Text MLP', 'LMF adapted', 'LNLN adapted')]
MODELS += [('MOSEI', name) for name in ('MRDF', 'Text MLP', 'LMF adapted')]
SEEDS = (4101, 4102, 4103)
REPEATS = (5101, 5102, 5103)
KEYS = ['id', 'video_id', 'seed', 'repeat', 'train_kind']
HASHES = {'MOSI': 'd3994fd25681f9c7ad6e9c6596a6fe9b4beb85ff7d478ba978b124139002e5f9',
          'MOSEI': '45eccfb748a87c80ecab9bfac29582e7b1466bf6605ff29d3b338a75120bf791'}


def checksum(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dataset_labels(path, name):
    if checksum(path) != HASHES[name]:
        raise ValueError(f'Unexpected {name} data file digest')
    with path.open('rb') as f:
        split = pickle.load(f)['test']
    ids = np.asarray(split['id'], dtype=str).ravel()
    assert len(set(ids)) == len(ids)
    labels = pd.Series(np.asarray(split['regression_labels']).ravel(), index=ids)
    assert len(labels) == {'MOSI':686, 'MOSEI':4659}[name]
    return labels


def filename(dataset, model):
    return dataset.lower() + '_' + model.lower().replace(' ', '_') + '.csv'


def rng_seed(label):
    return int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], 'little')


def clustered(frame, column, seed=21828):
    """Clip-weighted effect; resample whole videos after averaging each clip's repeats."""
    clips = frame.groupby(['video_id','id'], sort=True)[column].mean()
    a = clips.groupby(level=0, sort=True).agg(['sum','count']).to_numpy()
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(25):
        ix = rng.integers(len(a), size=(200,len(a)))
        samples.append(a[ix,0].sum(1) / a[ix,1].sum(1))
    low, high = np.quantile(np.concatenate(samples), [.025,.975])
    loo = (a[:,0].sum() - a[:,0]) / (a[:,1].sum() - a[:,1])
    return dict(mean=float(clips.mean()), low=float(low), high=float(high), clips=len(clips),
                videos=len(a), loo_min=float(loo.min()), loo_max=float(loo.max()))


def check_rows(frame, labels):
    assert not frame.duplicated(KEYS).any()
    assert (frame.id.str.split('$_$', regex=False).str[0] == frame.video_id).all()
    assert set(frame.seed) == set(SEEDS) and set(frame.repeat) == set(REPEATS)
    assert set(frame.train_kind) == {'post','pre_unk'}
    assert set(frame.id) == set(labels.index)
    assert (frame.groupby('id').size()==18).all()
    assert np.isfinite(frame[['post','pre_unk']].to_numpy()).all()


def stage_deltas(frame, labels):
    check_rows(frame, labels)
    frame = frame.copy()
    y = frame.id.map(labels).to_numpy()
    for stage in ('post','pre_unk'):
        frame[stage+'_ok'] = np.where(y!=0,100.*((frame[stage]>0)==(y>0)),np.nan)
        frame[stage+'_err'] = abs(frame[stage]-y)
    frame['acc'] = frame.post_ok-frame.pre_unk_ok
    frame['mae'] = frame.pre_unk_err-frame.post_err
    return frame


def calculate(frames):
    rows = []
    for dataset, model in MODELS:
        frame = frames[dataset, model]
        for kind in ('post','pre_unk'):
            subset = frame[frame.train_kind==kind]
            for measure, label in [('acc','acc2_gap_pp'),('mae','mae_increase')]:
                stats = clustered(subset.dropna(subset=[measure]), measure,
                                  rng_seed(f'{dataset}/{model}/{kind}/0.3'+measure))
                rows.append(dict(dataset=dataset,model=model,train_kind=kind,metric=label,**stats))
    return pd.DataFrame(rows)


def tex_table(rows):
    lines = [r'\begin{tabular}{lllrr}', r'\toprule',
             r'Data & Model & Train & $\Delta$Acc-2 (pp), 95\% CI & $\Delta$MAE, 95\% CI \\',r'\midrule']
    for ds, model in MODELS:
        for kind in ('post','pre_unk'):
            s = rows.query('dataset==@ds and model==@model and train_kind==@kind').set_index('metric')
            values=[]
            for metric, digits in [('acc2_gap_pp',2),('mae_increase',3)]:
                r=s.loc[metric]
                values.append(f'{r["mean"]:.{digits}f} [{r.low:.{digits}f}, {r.high:.{digits}f}]')
            lines.append(' & '.join([ds, model.replace(' adapted','*'), 'Post' if kind=='post' else 'Pre', *values])+r' \\')
    return '\n'.join([*lines,r'\bottomrule',r'\end{tabular}',''])


if __name__ == "__main__":
    import sys
    table = pd.read_csv(HERE / "summaries" / "table2.csv")
    rendered = tex_table(table)
    if rendered.strip() != (HERE / "expected" / "table2.tex").read_text().strip():
        sys.exit("Aggregate table differs from the reference.")
    print(rendered, end="")
