import unittest
import torch
from night import attach,attenuate
from night_plan import TASKS,cap
from net import Graph,Text
from optim import Transport
from train import update
from test_sweep import batch

class TestNight(unittest.TestCase):
    def test_endpoints(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from night_summary import summary
        import night
        import time
        class Tiny:
            def __init__(self,work,*args):
                self.name=work
            def batch(self,*args):return None
            def micro(self,*args):return batch(self.name)
        def validate(net,data,device,full):
            return dict(full=full,val_loss=2.,map=.25)
        with TemporaryDirectory() as d, patch.object(night,'Batches',Tiny), \
             patch.object(night,'validate',validate),patch.object(night,'Graph',lambda:Graph(True)), \
             patch.object(night,'Text',lambda w:Text(w,True)),patch.object(torch.nn.Module,'to',lambda self,*a:self), \
             patch.object(torch.cuda,'synchronize'),patch.object(torch.cuda,'get_device_name',return_value='mock'), \
             patch.object(torch.cuda,'max_memory_allocated',return_value=0), \
             patch.object(time,'monotonic',side_effect=iter(range(0,500000,1200))), \
             patch.dict(night.MATCH,dict(wmt=2,edu=2,ogbg=2)):
            with patch.dict(night.EARLY,dict(wmt=1,edu=1,ogbg=1)):
                for task in (7,39,69):
                    night.run(task,Path(d),Path(d)/str(task))
                    import json
                    rows=[json.loads(line) for line in (Path(d)/str(task)/'batches.jsonl').read_text().splitlines()]
                    self.assertEqual([r['active_alpha'] for r in rows],[3,0,0])
            root=Path(d)/'smol-atten-TEST0001'
            root.mkdir()
            for task in (3,7,10,42):
                night.run(task,root,root/str(task))
                rows=list(summary(root))
                self.assertEqual(len(rows),44)
                self.assertEqual(rows[task+1][2],'sf')
                self.assertEqual(rows[task+1][7],'done')
            root=Path(d)/'smol-rank32-TEST0001'
            root.mkdir()
            for task in (0,1,3,6,40):
                night.run(task,root,root/str(task))
                row=list(summary(root))[task+1]
                self.assertEqual(row[7],'done')
                self.assertNotEqual(row[12],'-')
                self.assertEqual(row[13], '1' if task!=40 else '-')
            for task in (1,33,65):
                night.run(task,Path(d),Path(d)/str(task))
                row=list(summary(Path(d)))[task+1]
                self.assertEqual(row[7:9],['done','3'])
                self.assertEqual(row[9],row[10])
                self.assertNotEqual(row[9],'-')

    def test_ridge(self):
        for n,d in ((5,12),(20,5)):
            x,g=torch.randn(n,d),torch.randn(n,7)
            mask=torch.arange(n)>1
            g[~mask]=0
            a=x[mask]
            gram=a.T@a
            rho=torch.linalg.eigvalsh(gram)[-1]/3
            v=g[mask]-a@torch.linalg.solve(gram+rho*torch.eye(d),a.T@g[mask])
            z=attenuate(x,g,3,mask)
            torch.testing.assert_close(z[mask],v)
            self.assertEqual(z[~mask].abs().sum(),0)
    def test_plan(self):
        from night_plan import MATCH,sites,SCHEDULES
        self.assertEqual({c for w,c,a,t,s in TASKS},{'sf','sf-history'})
        for work in MATCH:
            for case in ('sf','sf-history'):
                settings={(a,t,s) for w,c,a,t,s in TASKS if w==work and c==case}
                self.assertEqual(settings,{(0,'off','none')} | {(a,t,s) for a,t in SCHEDULES for s in sites(work)})

    def test_placement(self):
        from unittest.mock import patch
        for work,counts in [('edu',[1,9,13]),('wmt',[1,22,32]),('ogbg',[1,10])]:
            net=Graph(True) if work=='ogbg' else Text(work=='wmt',True)
            net.eval()
            data=batch(work)
            if work=='wmt':
                data[0][0,-2:]=0
                data[1][0,-1]=0
            args=data if work=='wmt' else data[:-1]
            def grad():
                net.zero_grad()
                out=net(*args)
                out.square().sum().backward()
                return out.detach(),torch.cat([p.grad.flatten() for p in net.parameters()])
            ref,original=grad()
            last=original
            for site,count in zip(('head','full','shared'),counts):
                handles=attach(net,work,3,site)
                with patch('night.attenuate',wraps=attenuate) as fn:
                    out,g=grad()
                    self.assertEqual(fn.call_count,count)
                    if work=='wmt':
                        calls=[int((~c.args[-1]).sum()) for c in fn.call_args_list]
                        self.assertEqual(calls.count(2),{'head':0,'full':9,'shared':13}[site])
                        self.assertTrue(set(calls)<={1,2})
                torch.testing.assert_close(ref,out)
                self.assertFalse(torch.equal(g,last))
                last=g
                for h in handles:h.remove()
                torch.testing.assert_close(grad()[1],original,rtol=0,atol=0)

    def test_suite(self):
        for work,case,alpha,schedule,site in TASKS:
            with self.subTest(work=work,case=case,alpha=alpha,schedule=schedule):
                torch.manual_seed(1031)
                net=Graph(True) if work=='ogbg' else Text(work=='wmt',True)
                attach(net,work,alpha,site)
                opt=Transport(net,case,100,limit=cap(work,case))
                for i in range(4):
                    row=update(net,opt,work,[batch(work),batch(work)],i%2)
                if '-' in case:self.assertGreater(row['raw_ratio'],0)
                self.assertTrue(all(p.isfinite().all() for p in net.parameters()))
    def test_head(self):
        for work in ('ogbg','edu','wmt'):
            torch.manual_seed(100)
            net=Graph(True) if work=='ogbg' else Text(work=='wmt',True)
            b=batch(work)
            args=b[:-1] if work!='wmt' else b
            net.eval()
            with torch.no_grad():ref=net(*args)
            g=torch.randn_like(ref)
            def backward():
                net.zero_grad()
                net(*args).backward(g)
                return [p.grad.clone() for p in net.parameters() if p.grad is not None]
            old=backward()
            handles=attach(net,work,3)
            with torch.no_grad():torch.testing.assert_close(ref,net(*args))
            new=backward()
            self.assertTrue(any(not torch.allclose(a,b) for a,b in zip(old,new)))
            if work=='ogbg':torch.testing.assert_close(old[-2],new[-2])
            for handle in handles:handle.remove()
            for a,b in zip(old,backward()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)

if __name__=='__main__':unittest.main()
