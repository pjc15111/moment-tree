"""Mini Nano on paired WikiText bytes. Run from the staged release."""
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from types import MethodType, SimpleNamespace
from unittest.mock import patch
import torch
from fixed_nano_plan import GRID,STEPS
from optim import Transport
import pair_probe

def model(seed,depth,*,width=64,transform=None,horizon=STEPS):
    build=pair_probe.build
    def schedule(*args):
        s=build(*args)
        for before,after in [('FINAL_TRAIN_STEPS = 2900',f'FINAL_TRAIN_STEPS = {horizon}'),
                             ('SETTINGS.get("SCHED_STEPS", 2900)',f'SETTINGS.get("SCHED_STEPS", {horizon})')]:
            assert s.count(before)==1
            s=s.replace(before,after)
        if transform is not None:
            anchor='                        update = muon_update(momentum_update)'
            assert s.count(anchor)==1
            s=s.replace(anchor,anchor+'\n                        update = gap_transform(p, update)')
        return s
    with patch.object(pair_probe,'build',schedule):
        env=pair_probe.tiny(seed,depth,fp32=True,width=width)
    env['gap_transform']=transform
    env['dist']=SimpleNamespace(get_rank=lambda:0,get_world_size=lambda:1,all_gather=lambda *a:None)
    assert env['FINAL_SCHEDULE_STEPS']==env['train_steps']==horizon
    net=env['model']
    group,=env['optimizer2'].param_groups
    ffn={p for block in net.blocks for p in (block.mlp.fc.weight,block.mlp.proj.weight)}
    ff=dict(group,params=[p for p in group['params'] if p in ffn])
    group['params']=[p for p in group['params'] if p not in ffn]
    env['optimizer2'].param_groups.append(ff)
    net.groups=MethodType(groups,net)
    return net,env,ff

def groups(net,span):
    for start in range(0,len(net.blocks),span):
        group=[]
        for b in net.blocks[start:start+span]:
            a=b.attn
            group.extend([(a.q,a.k,a.v),(a.proj,),(b.mlp.fc,),(b.mlp.proj,)])
        yield group

@torch.no_grad()
def validate(net,dev):
    net.eval()
    loss=sum(float(net(b[:,:-1],b[:,1:].contiguous())) for b in dev.split(16))/8192
    net.train()
    if not math.isfinite(loss):raise FloatingPointError('validation')
    return loss

def run(i,folder,stop=STEPS):
    seed,depth,case,geom,strength=GRID[i]
    assert 1<=stop<=STEPS
    train,valid=torch.load('mini-bytes.pt',map_location='cpu',weights_only=True)
    offset=(seed-1200)*8192
    dev=valid[offset:offset+8193].unfold(0,65,64)
    assert len(dev)==128
    ids=torch.randint(len(train)-64,(stop,8,1),generator=torch.Generator().manual_seed(seed+900))
    net,env,ff=model(seed,depth)
    ref=case=='soap46'
    native=env['optimizers'][0]
    fixed=(strength,geom) if strength else None
    counts=0
    max_error=0.
    trace={}
    def observe(name,u,c,result):
        nonlocal counts,max_error
        un,cn=u.norm(),c.double().norm()
        if un==0 or cn==0:
            assert torch.equal(result,u)
            return
        delta=result-u
        ratio=float(delta.norm()/un)
        error=abs(ratio-abs(strength))
        if not error<=1e-5:raise FloatingPointError((step,name,ratio))
        max_error=max(max_error,error)
        counts+=1
        if checkpoint:
            sv=torch.linalg.svdvals(delta)
            rank=float(torch.special.entr(sv/sv.sum()).sum().exp())
            trace[name]=[ratio,float((u*delta).sum()/(un*delta.norm())),rank,float(cn/un)]
    if not ref:
        opt=Transport(net,case,STEPS,fixed=fixed,observe=observe)
        assert len(opt.selected)==depth*6
    with (folder/f'{i:04}.jsonl').open('x') as f:
        def emit(**row):print(json.dumps(row,allow_nan=False),file=f,flush=True)
        emit(task=i,seed=seed,depth=depth,case=case,geometry=geom,strength=strength,
             horizon=STEPS,stop=stop,columns=['ratio','cosine','effective_rank','raw_to_native'])
        elapsed=0.
        try:
            for step,b in enumerate(train[ids+torch.arange(65)],1):
                checkpoint=step in (1,4,16,32,64,stop) or step%128==0
                trace.clear()
                start=perf_counter()
                if ref:native.nesterov_step()
                else:
                    opt.begin()
                    opt.capture=True
                loss=net(b[:,:-1],b[:,1:].contiguous())
                loss.backward()
                if not loss.isfinite():raise FloatingPointError('train')
                if ref:
                    env['set_hparams'](step-1)
                    ff['lr']*=.125
                    native.step()
                else:
                    opt.capture=False
                    for p in net.parameters():p.grad.div_(512)
                    torch.nn.utils.clip_grad_norm_(net.parameters(),.5 if opt.family=='mix' else 1.,error_if_nonfinite=True)
                    opt.step(1.)
                net.zero_grad(set_to_none=True)
                elapsed+=perf_counter()-start
                if checkpoint:
                    emit(step=step,train=float(loss.detach())/512,val=validate(net,dev),
                         seconds=elapsed,active=counts,max_error=max_error,matrices=trace)
            if fixed and not counts:raise RuntimeError('no active correction')
            emit(done=stop==STEPS,step=step)
        except Exception as exc:
            emit(error=str(exc))
            raise

if __name__=='__main__':
    torch.set_num_threads(1)
    i=int(sys.argv[1])
    assert 0<=i<len(GRID)
    run(i,Path(sys.argv[2]))
