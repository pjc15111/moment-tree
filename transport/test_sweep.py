from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch
from train import update,restore,save,average_precision
from net import Text,Graph
from optim import Transport,product
from plan import TASKS,WORK,CASES

def batch(work):
    if work=='ogbg':
        return (torch.randn(8,9),torch.randn(8,3),torch.stack([torch.arange(8),torch.arange(8)^1],1),
                torch.arange(8)//4,torch.arange(8)//4,2,torch.randint(0,2,(2,128)).float())
    return torch.randint(1,64,(2,8)),torch.randint(1,64,(2,8))

class Test(unittest.TestCase):
    def test_all(self):
        self.assertEqual(len(set(TASKS)),57)
        for work,case in TASKS:
            with self.subTest(work=work,case=case),TemporaryDirectory() as d:
                path=Path(d)/'weights.pt'
                def make():
                    net=Graph(True) if work=='ogbg' else Text(work=='wmt',True)
                    return net,Transport(net,case,100)
                def step(net,opt,i):
                    torch.manual_seed(i)
                    return update(net,opt,work,[batch(work),batch(work)],1)
                torch.manual_seed(100)
                a,u=make()
                for i in range(3):step(a,u,i)
                save(path,a,u,case,1,1.,42)
                r=step(a,u,3)
                b,v=make()
                self.assertEqual(restore(path,b,v,case,2,'cpu'),(1.,42))
                self.assertEqual(r,step(b,v,3))
                for p,q in zip(a.parameters(),b.parameters(),strict=True):
                    torch.testing.assert_close(p,q,rtol=0,atol=0)
                if u.mode:self.assertGreater(r['raw_ratio'],0)
    def test_product(self):
        group=[('a',slice(0,2),slice(0,4),True),('b',slice(2,5),slice(0,4),False)]
        x=torch.randn(10,4)
        d=torch.randn(10,5)
        B=d.T@d
        delta={'a':torch.randn(2,4),'b':torch.randn(3,4)}
        big=torch.cat([x,x],1)
        direct=B@torch.block_diag(*delta.values())@big.T@big
        for (k,j,l),(_,r,_,_),c in zip(product(group,x.T@x,B,delta),group,[0,4]):
            torch.testing.assert_close(j,direct[r,c:c+4],atol=.0001,rtol=.0001)
            torch.testing.assert_close(l,B[r,r]@delta[k]@(x.T@x))
    def test_ap(self):
        self.assertEqual(average_precision(torch.tensor([[1.],[1.],[.5]]),torch.tensor([[1.],[0.],[-1.]])),.5)
if __name__=='__main__':unittest.main()
