"""Aligned-50 whole-word span selection used in the paired stage comparison."""
import hashlib

import numpy as np

def group_positions(row, tokenizer):
    words = tokenizer.convert_ids_to_tokens(row[0].astype(int))
    groups = []
    for p,w in enumerate(words):
        if not row[1,p] or int(row[0,p]) in tokenizer.all_special_ids: continue
        if w.startswith('##') and groups and groups[-1][-1] == p-1: groups[-1].append(p)
        else: groups.append([p])
    return groups

def windows(ids, tokens, rate, repeat, tokenizer):
    mask = np.zeros((len(ids),50),dtype=bool); rows=[]
    for i,id_ in enumerate(ids):
        groups=group_positions(tokens[i],tokenizer)
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{id_}:{repeat}'.encode()).digest()[:8],'little'))
        length=min(len(groups)-1,max(1,int(np.floor(len(groups)*rate+.5)))) if len(groups)>=2 else 0
        first=int(rng.integers(len(groups)-length+1)) if length else 0
        positions=[p for g in groups[first:first+length] for p in g]
        if positions:
            assert positions == list(range(positions[0],positions[-1]+1)), 'Noncontiguous content window'
            mask[i,positions]=True
        for g in groups: assert mask[i,g].all() or not mask[i,g].any()
        assert not set(tokens[i,0,positions]) & set(tokenizer.all_special_ids)
        assert mask[i].sum()<sum(map(len,groups)) or not mask[i].any()
        rows.append({'id':str(id_),'video_id':str(id_).split('$_$')[0], 'rate':rate,'repeat':repeat,
                     'start':positions[0] if positions else -1,'stop':positions[-1]+1 if positions else -1,
                     'total_groups':len(groups),'masked_groups':length,'content_wordpieces':sum(map(len,groups)),
                     'masked_wordpieces':len(positions),'actual_fraction':len(positions)/max(1,sum(map(len,groups))),
                     'masked_text':tokenizer.decode(tokens[i,0,positions]), 'short_no_mask':length==0})
    return mask,rows

