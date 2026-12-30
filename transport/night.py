"""One independent training hour. No checkpoint or continuation dependency."""
import json
import sys
import time
from pathlib import Path
import torch
from batches import Batches,BATCH,MICRO,HORIZON
from net import Graph,Text
from optim import Transport
from train import update,validate
from night_plan import tasks_for,SEED,MATCH,SECONDS,EARLY,cap


def attenuate(x,g,alpha,mask=None):
    # Use the smaller of token and feature Gram matrices. Ignore WMT padding.
    a=x.detach().float().reshape(-1,x.size(-1))
    b=g.float().reshape(-1,g.size(-1))
    if mask is not None:
        a=a*mask.reshape(-1,1)
    small=len(a)<=a.size(1)
    gram=a@a.T if small else a.T@a
    ridge=torch.linalg.eigvalsh(gram)[-1].clamp_min(1e-12)/alpha
    gram.diagonal().add_(ridge)
    v=ridge*torch.linalg.solve(gram,b) if small else b-a@torch.linalg.solve(gram,a.T@b)
    return v.reshape_as(g).to(g.dtype)


def attach(net,work,alpha,site='head',approx=None):
    handles=[]
    if not alpha:return handles
    if site not in ('head','full','shared') or (site=='shared' and work=='ogbg'):
        raise ValueError(site)
    names={m:n for n,m in net.named_modules()}
    masks={}
    def remember(m,args):
        if torch.is_grad_enabled():
            masks.update(source=args[0].ne(0),target=args[1].ne(0))
    if work=='wmt':handles.append(net.register_forward_pre_hook(remember))

    def filter_edge(x,key,name,features=None):
        if torch.is_grad_enabled() and x.requires_grad:
            a=x.detach() if features is None else features
            mask=masks.get(key)
            if approx is None:
                x.register_hook(lambda g:attenuate(a,g,alpha,mask))
            else:
                x.register_hook(lambda g:approx.apply(name,a,g,alpha,mask))

    def linear(module,key,queue=None):
        def enter(m,args):
            x=args[0]
            filter_edge(x,key,names[m])
            if queue is not None and torch.is_grad_enabled():
                queue.append((names[m]+'.skip',x.detach()))
        handles.append(module.register_forward_pre_hook(enter))

    def layer(block,key):
        # One projection input per residual addition, in forward order.
        queue=[] if site=='shared' else None
        if queue is not None:
            def skip(m,args):
                if torch.is_grad_enabled():filter_edge(args[0],key,*queue.pop())
            handles.append(block.skip.register_forward_pre_hook(skip))
        # Self-attention Q/K/V share one input. Filter their sum once.
        linear(block.self_att.q,key)
        linear(block.self_att.out,key,queue)
        if hasattr(block,'cross'):
            linear(block.cross.q,key)
            linear(block.cross.out,key,queue)
        linear(block.ff[0],key)
        linear(block.ff[2],key,queue)

    if work=='ogbg':
        linear(net.readout,None)
        if site=='full':
            for step in net.steps:
                for mlp in step:linear(mlp[0],None)
    else:
        def output(key):
            return lambda m,args,x:filter_edge(x,key,names[m])
        handles.append(net.norm.register_forward_hook(output('target')))
        if site!='head':
            if work=='wmt':
                for block in net.encoder:layer(block,'source')
                # All decoder cross-attention K/V consume this same memory.
                handles.append(net.encnorm.register_forward_hook(output('source')))
            for block in net.blocks:layer(block,'target')
    return handles


def run(task,root,out,*,config=None,seed=SEED):
    start=time.monotonic()
    if config is None:
        work,case,alpha,schedule,site=tasks_for(out.parent.name)[task]
        test='native'
    else:
        # Preserve the separate graph-only transport ablations.
        work,case,alpha,test=config
        site='head' if alpha else 'none'
        schedule='constant' if alpha else 'off'
    cutoff=EARLY[work] if schedule=='early' else None
    active=alpha
    device='cuda'
    gpu=torch.cuda.get_device_name()
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    data=Batches(work,root,seed)
    net=(Graph() if work=='ogbg' else Text(work=='wmt')).to(device)
    approx=None
    if alpha and out.parent.name.startswith('smol-rank32-'):
        from night_rank import RankRidge
        approx=RankRidge(work,seed)
    handles=attach(net,work,alpha,site,approx)
    opt=Transport(net,case,HORIZON[work],probe=test,limit=cap(work,case))
    n,m=BATCH[work],MICRO[work]
    period={'ogbg':1000,'edu':250,'wmt':500}[work]
    step=seen=0
    elapsed=0.
    out.mkdir()
    with (out/'batches.jsonl').open('x') as batches,(out/'metrics.jsonl').open('x') as metrics, (out/'fidelity.jsonl').open('x') as fidelity:
        def log(f,**row):
            print(json.dumps(dict(task=task,work=work,case=case,alpha=alpha,test=test,
                 seed=seed,gpu=gpu,rank=approx.rank if approx else None,site=site,step=step,schedule=schedule,active_alpha=active,samples=step*n,targets_seen=seen,
                 elapsed=elapsed,wall=time.monotonic()-start,**row),allow_nan=False),file=f,flush=True)
        try:
            while elapsed<SECONDS:
                if step==cutoff:
                    for handle in handles:handle.remove()
                    active=0.
                    if approx:approx.cache.clear()
                tick=time.monotonic()
                if approx and active:approx.begin(step+1,n//m,EARLY[work])
                torch.manual_seed(seed+step+1)
                batch=data.batch(step)
                micros=(data.micro(batch,i,device) for i in range(0,n,m))
                row=update(net,opt,work,micros,(step*7+seed)%(n//m))
                if approx and active and torch.stack(approx.checks).any():
                    raise FloatingPointError('rank-32 ridge solve failed')
                torch.cuda.synchronize()
                dt=time.monotonic()-tick
                step+=1
                elapsed+=dt
                seen+=row['targets']
                log(batches,seconds=dt,**row)
                if approx and active and approx.samples:
                    started=time.monotonic()
                    for diag in approx.diagnostics(attenuate):
                        log(fidelity,**diag)
                    log(fidelity,diagnostic_seconds=time.monotonic()-started)
                full=elapsed>=SECONDS or step==MATCH[work]
                if full or step%period==0 or step==10 or (config is None and step in (25,50,100,EARLY[work],2*EARLY[work])):
                    record=validate(net,data,device,full)
                    log(metrics,**record,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                    print(step,round(elapsed),record,flush=True)
        except Exception as exc:
            log(metrics,error=repr(exc))
            raise
    (out/'complete').touch()


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
