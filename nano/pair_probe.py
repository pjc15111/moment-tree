"""Small CPU probe. Run from the project root, with no torchrun or downloads."""
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor

import torch
from leaders import build
from pair_moves import pairs,unpack,put,parts

STEPS = 128
MODES = ('ordinary','cancel','half','length')
SEEDS = range(702,708)


def tiny(seed,depth=2,fp32=False,width=64):
    # Use only the pinned classes, CPU initialization and schedule. Drop the
    # distributed runtime, log writer, data loader and training loop entirely.
    s = build('leaders','r46-n1',seed,4)
    s = s[:s.index('# torchrun sets these env variables')] + '''
from unittest.mock import Mock
dist = Mock()
dist.get_rank.return_value = 0
dist.get_world_size.return_value = 1
torch.manual_seed(SEED)
model = GPT(256,2,64)
''' + s[s.index('#       Init & Optim Hyperparams'):s.index('#        Training and Validation')]
    s = s.replace('model = GPT(256,2,64)',f'model = GPT(256,{int(depth)},{int(width)})'+('.float()' if fp32 else ''))
    s = s.replace('head_dim=128','head_dim=32')
    s = s.replace('torch.backends.cuda.enable_cudnn_sdp(False)','')
    env = {}
    with patch.object(sys,'argv',[__file__]):
        exec(compile(s,'tiny_pair','exec'),env)
    assert env['optimizers'][0].prefill_steps>STEPS
    return env


def corpus(validation_tokens=8193,train_tokens=200000):
    cache = torch.load('data/lm/wiki.pt',weights_only=True,mmap=True)
    vocab = json.loads(Path('data/lm/vocab.json').read_text())
    # Every byte has a unique BPE symbol. Any consistent numbering suffices.
    ids = {c:i for i,c in enumerate(sorted(set(''.join(vocab))))}
    assert len(ids)==256
    lookup = {i:bytes(ids[c] for c in word) if i>=4 else bytes([ids['Ċ']])
              for word,i in vocab.items()}
    def decode(split,n):
        data = b''.join(lookup[i] for i in cache[split][:n].tolist())
        return torch.tensor(list(data),dtype=torch.long)
    return decode('train',train_tokens),decode('validation',validation_tokens)


def energy(pair):
    return sum(x.square().sum() for x in pair)


@torch.no_grad()
def correct(state,mode,measure):
    stats = {kind:torch.zeros(5,dtype=torch.double) for kind in ('mlp','vo','qk')}
    for spec,(a,b) in state:
        kind = spec[0]
        c,d = unpack(*spec)
        u,v = c-a,d-b
        neutral,shared,other = parts(kind,a,b,u,v)
        if measure:
            g,h = unpack(*spec,grad=True)
            stats[kind] += torch.stack((energy((u,v)),energy(neutral),energy(shared),
                                        energy((g,h)),energy(parts(kind,a,b,g,h)[0])))
        if mode=='ordinary':
            continue
        if mode=='length':
            # Same per-pair norm as half, direction of cancel.
            denom = energy(shared)+energy(other)
            factor = ((.25*energy(shared)+energy(other))/denom.clamp_min(1e-30)).sqrt()
        else:
            factor = 1.
        scale = .5 if mode=='half' else 1.
        da,db = (factor*(o+scale*s) for o,s in zip(other,shared))
        put(*spec,a+da,b+db)
    return stats


def trial(job):
    torch.set_num_threads(1)
    seed,mode = job
    train,val = corpus()
    env = tiny(seed)
    net,opt = env['model'],env['optimizers'][0]
    ids = torch.randint(len(train)-64,(STEPS,8,1),generator=torch.Generator().manual_seed(seed+900))
    batches = train[ids+torch.arange(65)]
    dev = val[:8193].unfold(0,65,64).reshape(-1,8,65)
    rows=[]
    for step,batch in enumerate(batches):
        opt.nesterov_step()
        loss = net(batch[:,:-1],batch[:,1:].contiguous())
        assert loss.isfinite()
        loss.backward()
        env['set_hparams'](step)
        state = [(spec,unpack(*spec)) for block in net.blocks for spec in pairs(block)]
        opt.step()
        stats = correct(state,mode,mode=='ordinary')
        net.zero_grad(set_to_none=True)
        row = dict(seed=seed,mode=mode,step=step+1,train=loss.item()/512,val='')
        if step+1 in (1,32,64,128):
            with torch.no_grad():
                row['val'] = sum(net(b[:,:-1],b[:,1:].contiguous()).item() for b in dev)/8192
        for kind,values in stats.items():
            for label,value in zip(('move','null','shared','grad','grad_null'),values):
                row[kind+'_'+label] = value.item() if mode=='ordinary' else ''
        rows.append(row)
    return rows


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool, open(sys.argv[1],'w') as f:
        writer = None
        for rows in pool.map(trial,[(s,m) for s in SEEDS for m in MODES]):
            if writer is None:
                writer = csv.DictWriter(f,fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(rows[-1]['seed'],rows[-1]['mode'],rows[-1]['val'],flush=True)
