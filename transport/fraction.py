"""Fractional training points, unchanged Schedule-Free evaluation and update."""
import json
import math
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch
from fraction_plan import GRID,WORK,SECONDS
from optim import Transport
from net import Text,Graph
from train import objective,average_precision
from batches import Batches

FIT=json.loads(Path(__file__).with_name('fraction_fit.json').read_text())


class History:
    """Combine normalized exponential averages of z with age-dependent masses."""
    def __init__(self,alpha):
        if alpha==1:
            self.decay=self.coeff=torch.ones(1,dtype=torch.float64)
        else:
            self.coeff=torch.tensor(FIT['weights'][str(alpha)],dtype=torch.float64)
            self.decay=torch.tensor(FIT['decay'],dtype=torch.float64)
        self.mass=torch.zeros_like(self.coeff)
        self.bank=None

    @torch.no_grad()
    def push(self,z):
        self.mass.mul_(self.decay).add_(1)
        if self.bank is None:
            self.bank=z.expand(len(self.mass),-1).clone()
            return z
        self.bank.lerp_(z,self.mass.reciprocal().float()[:,None])
        weight=self.mass*self.coeff
        return (weight/weight.sum()).float() @ self.bank


class FractionSF(Transport):
    def __init__(self,net,work,rule,value,scale):
        # The parent uses 1.5% warmup and no decay schedule for SF.
        super().__init__(net,'sf',round(WORK[work][2]/.015),lr_scale=scale)
        self.history=History(value) if rule=='frac' else None
        self.beta=value

    @torch.no_grad()
    def begin(self):
        self.x={k:p.clone() for k,p in self.par.items()}
        z=self.state['weights']
        if self.history is None:
            for k,p in self.par.items():p.lerp_(z[k]['z'],1-self.beta)
        elif self.state['step']:
            # z_0 initializes the first forward. History starts with z_1.
            y=self.history.push(torch.cat([z[k]['z'].reshape(-1) for k in self.par]))
            offset=0
            for p in self.par.values():
                p.copy_(y[offset:offset+p.numel()].view_as(p))
                offset+=p.numel()


class Stream:
    def __init__(self,work,seed,root,bytefile):
        self.work=work
        self.n,self.length,_=WORK[work]
        self.rng=np.random.default_rng(seed+900)
        if work=='nano':
            self.train,valid=torch.load(bytefile,weights_only=True,map_location='cpu')
            self.valid=valid.unfold(0,65,64)
            self.limit=len(self.valid)//self.n
        elif work=='edu':
            def tokens(split):
                return np.memmap(root/f'finewebedu_{split}_000001.bin' if split=='train'
                                 else root/'finewebedu_val_000000.bin',np.uint16,'r',offset=1024)
            self.train,self.valid=tokens('train'),tokens('val')
            self.limit=16
        elif work=='wmt':
            def packed(name):
                return np.memmap(root/name,np.int16,'r').reshape(-1,2,256)
            self.train,self.valid=packed('wmt0.bin'),packed('valid.bin')
            self.limit=32
        else:
            self.graph=Batches('ogbg',root,seed)
            self.limit=64

    def get(self,i,valid=False):
        if self.work=='ogbg':
            ids=self.graph.batch(i//8,valid)
            return self.graph.micro(ids,(i%8)*self.n,'cpu')
        data=self.valid if valid else self.train
        if self.work=='nano':
            if valid:return data[i*self.n:(i+1)*self.n]
            index=self.rng.integers(len(data)-64,size=(self.n,1))
            return data[torch.from_numpy(index)+torch.arange(65)].long()
        if self.work=='edu':
            j=i*self.length if valid else self.rng.integers(len(data)-self.length)
            row=torch.from_numpy(data[j:j+self.length+1].astype(np.int64))[None,:]
            return row[:,:-1],row[:,1:]
        j=i if valid else self.rng.integers(len(data))
        x,y=torch.from_numpy(data[j].astype(np.int64))
        # Remove trailing padding on each side independently.
        return x[None,:int(x.ne(0).sum())],y[None,:int(y.ne(0).sum())]


def build(work,seed):
    torch.manual_seed(seed)
    if work=='nano':
        from fixed_nano import model
        return model(seed,4,width=96,horizon=32000)[0]
    if work=='ogbg':return Graph(True,width=64)
    return Text(work=='wmt',True,True,width=64)


def loss(net,work,b):
    if work=='nano':
        return net(b[:,:-1],b[:,1:].contiguous()),b.size(0)*64,None
    return objective(net,work,b)


@torch.no_grad()
def evaluate(net,data):
    net.eval()
    total=count=0
    preds,labels=[],[]
    for i in range(data.limit):
        b=data.get(i,True)
        l,n,out=loss(net,data.work,b)
        total+=float(l)
        count+=int(n)
        if out is not None:
            preds.append(out)
            labels.append(b[-1])
    net.train()
    val=total/count
    if not math.isfinite(val):raise FloatingPointError('nonfinite validation loss')
    return dict(val=val,map=average_precision(torch.cat(preds),torch.cat(labels)) if preds else None)


def advance(net,opt,data,i):
    net.zero_grad(set_to_none=True)
    opt.begin()
    b=data.get(i)
    l,n,_=loss(net,data.work,b)
    value=l/n
    if not torch.isfinite(value):raise FloatingPointError('nonfinite train loss')
    value.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step(1.)
    return float(value.detach()),int(n)


def run(task,out,root,bytefile,*,stop=None):
    work,seed,scale,rule,value=GRID[task]
    meta=dict(task=task,work=work,seed=seed,scale=scale,rule=rule,value=value)
    step=targets=0
    train_s=0.
    start=perf_counter()
    with (out/f'{task:04d}.jsonl').open('x') as f:
        def emit(**row):
            print(json.dumps(dict(**meta,step=step,targets=targets,train_s=train_s,
                      wall=perf_counter()-start,**row),allow_nan=False),file=f,flush=True)
        emit(event='start')
        try:
            data=Stream(work,seed,root,bytefile)
            net=build(work,seed)
            opt=FractionSF(net,work,rule,value,scale)
            # Same data and dropout streams across variants. Validation uses eval mode.
            torch.manual_seed(seed+1)
            start_train=perf_counter()
            next_time=300
            while True:
                tick=perf_counter()
                train,n=advance(net,opt,data,step)
                train_s+=perf_counter()-tick
                targets+=n
                step+=1
                seconds=perf_counter()-start_train
                final=step>=stop if stop else seconds>=SECONDS
                if final or step in (16,64,128) or step%max(256,2**(step.bit_length()-3))==0 or seconds>=next_time:
                    scores=evaluate(net,data)
                    emit(event='eval',seconds=seconds,train=train,**scores)
                    if seconds>=next_time:next_time+=300
                if final:break
            emit(event='smoke' if stop else 'done')
        except Exception as exc:
            emit(event='error',error=repr(exc))
            raise


if __name__=='__main__':
    torch.set_num_threads(1)
    run(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),Path('mini-bytes.pt'),
        stop=5 if sys.argv[4:]==['--smoke'] else None)
