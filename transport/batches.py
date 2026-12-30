from pathlib import Path
import numpy as np
import torch

BATCH={'ogbg':512,'edu':64,'wmt':128}
MICRO={'ogbg':64,'edu':4,'wmt':16}
HORIZON={'ogbg':52000,'edu':72000,'wmt':120000}

class Batches:
    def __init__(self,name,root,seed):
        self.name=name
        self.seed=seed
        self.epoch=None
        if name=='ogbg':
            with np.load(root/'ogbg.npz') as f:self.graph={k:f[k] for k in f.files}
            self.offsets=[np.r_[0,self.graph[k].cumsum()] for k in ('nn','ne')]
            self.n=len(self.graph['train'])
            self.nval=len(self.graph['valid'])
        elif name=='wmt':
            self.train=np.concatenate([np.memmap(root/f'wmt{i}.bin',np.int16,'r').reshape(-1,2,256) for i in range(4)])
            self.valid=np.memmap(root/'valid.bin',np.int16,'r').reshape(-1,2,256)
            self.n,self.nval=len(self.train),len(self.valid)
        else:
            self.root=root
            self.n=0
            self.nval=1024
            self.shards={}
    def edu(self,step,n,valid):
        # Each shard is a contiguous GPT-2 token stream with a 1 KiB header.
        offset=step*n*1024
        shard=0 if valid else 1+(offset//100_000_000)%99
        def load(i):
            if i not in self.shards:
                name='val' if i==0 else 'train'
                self.shards[i]=np.memmap(self.root/f'finewebedu_{name}_{i:06d}.bin',np.uint16,'r',offset=1024)
            return self.shards[i]
        start=offset%100_000_000
        tokens=load(shard)[start:start+n*1024+1]
        if len(tokens)<n*1024+1:
            tokens=np.concatenate([tokens,load(shard%99+1)[:n*1024+1-len(tokens)]])
        return tokens[:-1].reshape(n,1024),tokens[1:].reshape(n,1024)
    def batch(self,step,valid=False):
        name=self.name
        n=BATCH[name]
        if name=='edu':return self.edu(step,n,valid)
        if valid:
            ids=np.arange(step*n,min(self.nval,(step+1)*n))
        else:
            epoch,index=divmod(step,self.n//n)
            if self.epoch!=epoch:
                self.ids=np.random.default_rng(self.seed+epoch).permutation(self.n)
                self.epoch=epoch
            ids=self.ids[index*n:(index+1)*n]
        if name=='wmt':
            a=(self.valid if valid else self.train)[ids]
            return a[:,0],a[:,1]
        return self.graph['valid' if valid else 'train'][ids]
    def micro(self,batch,start,device):
        end=start+MICRO[self.name]
        if self.name!='ogbg':
            return tuple(torch.as_tensor(v[start:end].astype(np.int64),device=device) for v in batch)
        ids=batch[start:end]
        d=self.graph
        def indices(offset):
            lengths=offset[ids+1]-offset[ids]
            row=np.repeat(np.arange(len(ids)),lengths)
            base=lengths.cumsum()-lengths
            return offset[ids[row]]+np.arange(len(row))-base[row],row,base
        nodes,ni,base=indices(self.offsets[0])
        edges,ei,_=indices(self.offsets[1])
        ij=d['ij'][edges]+base[ei,None]
        def tensor(a):return torch.as_tensor(a,device=device)
        # The raw OGB archive stores each molecular bond once.
        return (tensor(d['x'][nodes]).float(),tensor(np.tile(d['e'][edges],(2,1))).float(),
                tensor(np.vstack([ij,ij[:,::-1]])),tensor(ni),tensor(np.tile(ei,2)),
                len(ids),tensor(d['y'][ids]).float())
