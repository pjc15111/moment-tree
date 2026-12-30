"""Offline miniatures using real examples with reduced sequence lengths."""
from pathlib import Path
import torch
from night import attach
from night_plan import PAIRS,SEED,cap,sites
from net import Graph,Text
from batches import Batches,HORIZON
from train import update,objective
from optim import Transport

if __name__=='__main__':
    for work,_,case in PAIRS:
        torch.manual_seed(SEED)
        data=Batches(work,Path(__file__).resolve().parents[1]/'data/transport',SEED)
        for site in sites(work):
            torch.manual_seed(SEED)
            net=Graph() if work=='ogbg' else Text(work=='wmt',True,True)
            attach(net,work,3,site)
            opt=Transport(net,case,HORIZON[work],limit=cap(work,case))
            def sample(i,valid):
                b=data.micro(data.batch(i,valid),0,'cpu')
                return b if work=='ogbg' else tuple(a[:2,:64] for a in b)
            for i in range(4):
                row=update(net,opt,work,[sample(i,False)],0,graphs=64)
            assert row['raw_ratio']>0
            net.eval()
            with torch.no_grad():
                l,n,_=objective(net,work,sample(0,True))
                assert torch.isfinite(l/n)
                print(work,case,site,row['raw_ratio'],float(l/n))
            del net,opt
        del data
