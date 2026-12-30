import json, math, os, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from batches import Batches, BATCH, MICRO, HORIZON
from net import Text,Graph
from optim import Transport
from plan import TASKS

def objective(net,work,batch):
    *args,y=batch
    if work=='wmt':args.append(y)
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=y.is_cuda):
        logits=net(*args)
        if work=='ogbg':
            m=y>=0
            loss=(F.binary_cross_entropy_with_logits(logits,y.clamp_min(0),reduction='none')*m).sum()
            return loss,m.sum(),logits
        loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=0 if work=='wmt' else -100,
                             reduction='sum',label_smoothing=.2 if work=='wmt' and net.training else 0.)
        return loss,(y!=0).sum() if work=='wmt' else y.numel(),None

def update(net,opt,work,batches,chosen,*,graphs=None):
    opt.begin()
    net.zero_grad(set_to_none=True)
    total=count=0
    for i,batch in enumerate(batches):
        opt.capture=i==chosen
        loss,n,_=objective(net,work,batch)
        loss.backward()
        total+=loss.detach()
        count+=n
    opt.capture=False
    for p in net.parameters():p.grad.div_(count)
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.5 if opt.family=='mix' else 1.)
    # Hooks saw summed losses. For OGB average over observed tasks per graph.
    info=opt.step((graphs or BATCH[work])/count if work=='ogbg' else 1.)
    loss=float(total/count)
    if not math.isfinite(loss+float(norm)+info['raw_ratio']):raise FloatingPointError(info)
    return dict(loss=loss,norm=float(norm),targets=int(count),**info)

def average_precision(pred,y):
    # Work one task at a time, combining tied predictions.
    ap=[]
    for p,label in zip(pred.T,y.T):
        valid=label>=0
        label=label[valid]
        if not (label.eq(1).any() and label.eq(0).any()):continue
        values,idx=p[valid].sort(descending=True)
        ends=values.unique_consecutive(return_counts=True)[1].cumsum(0)
        hits=label[idx].cumsum(0)[ends-1]
        ap.append((hits.diff(prepend=hits.new_zeros(1))*hits/ends).sum()/hits[-1])
    return float(torch.stack(ap).mean()) if ap else None

@torch.no_grad()
def validate(net,data,device,full):
    net.eval()
    work=data.name
    total=count=0
    preds,labels=[],[]
    limit=data.nval if full else dict(ogbg=4096,wmt=512,edu=128)[work]
    for j in range(math.ceil(limit/BATCH[work])):
        batch=data.batch(j,True)
        n=len(batch) if work=='ogbg' else len(batch[0])
        for a in range(0,n,MICRO[work]):
            b=data.micro(batch,a,device)
            loss,c,logits=objective(net,work,b)
            total+=loss
            count+=c
            if logits is not None:
                preds.append(logits.float().cpu())
                labels.append(b[-1].cpu())
    net.train()
    loss=float(total/count)
    if not math.isfinite(loss):raise FloatingPointError(loss)
    metrics=dict(val_loss=loss,full=full,val_targets=int(count))
    if preds:metrics['map']=average_precision(torch.cat(preds),torch.cat(labels))
    else:metrics['perplexity']=math.exp(min(80,loss))
    return metrics

def restore(path,net,opt,ident,rnd,device):
    if not path.exists():
        assert rnd==1
        return 0.,0
    ck=torch.load(path,weights_only=True,map_location=device,mmap=True)
    assert ck['id']==ident and ck['round']==rnd-1
    net.load_state_dict(ck['net'])
    opt.state=ck['opt']
    return ck['elapsed'],ck['seen']

def save(path,net,opt,ident,rnd,elapsed,seen):
    tmp=path.with_suffix('.part')
    torch.save(dict(id=ident,round=rnd,elapsed=elapsed,seen=seen,net=net.state_dict(),opt=opt.state),tmp)
    os.replace(tmp,path)

def run(task,rnd,root,out,weights):
    work,case=TASKS[task]
    seed=1030
    ident=(work,case,seed)
    device='cuda'
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    data=Batches(work,root,seed)
    net=(Graph() if work=='ogbg' else Text(work=='wmt')).to(device)
    opt=Transport(net,case,HORIZON[work])
    path=weights/f'{task}.pt'
    prior,seen=restore(path,net,opt,ident,rnd,device)
    step=opt.state['step']
    gpu=torch.cuda.get_device_name()
    print(ident,rnd,step,gpu,flush=True)
    n,m=BATCH[work],MICRO[work]
    def log(f,**row):
        print(json.dumps(dict(step=step,samples=step*n,targets_seen=seen,**row),allow_nan=False),file=f,flush=True)
    with (out/'batches.jsonl').open('w') as batches,(out/'metrics.jsonl').open('w') as metrics:
        elapsed=prior
        while elapsed-prior<3600:
            start=time.monotonic()
            # Step-indexed RNG provides the same dropout draws after restart.
            torch.manual_seed(seed+step+1)
            batch=data.batch(step)
            micros=(data.micro(batch,i,device) for i in range(0,n,m))
            row=update(net,opt,work,micros,(step*7+seed)%(n//m))
            torch.cuda.synchronize()
            dt=time.monotonic()-start
            step+=1
            elapsed+=dt
            seen+=row['targets']
            log(batches,**row,seconds=dt,elapsed=elapsed)
            full=elapsed-prior>=3600
            period={'ogbg':1000,'edu':250,'wmt':500}[work]
            if full or step%period==0 or (rnd==1 and step==10):
                record=validate(net,data,device,full)
                log(metrics,**record,gpu=gpu,elapsed=elapsed,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                print(step,round(elapsed),record,flush=True)
    save(path,net,opt,ident,rnd,elapsed,seen)
    (out/'complete').touch()

if __name__=='__main__':
    run(int(sys.argv[1]),int(sys.argv[2]),*map(Path,sys.argv[3:]))
