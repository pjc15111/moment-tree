import json
from pathlib import Path
import unittest
import torch
from night import attach,attenuate
from night_rank import RankRidge
from night_plan import tasks_for,ATTEN
from net import Graph,Text
from test_sweep import batch
from train import update
from optim import Transport


class TestRank(unittest.TestCase):
    def test_reference(self):
        for n,d in [(17,45),(96,24)]:
            a=torch.randn(n,d)
            mask=torch.arange(n)>1
            g=torch.randn(n,8)
            r=RankRidge('edu',1031)
            r.begin(1,1,10)
            rng=torch.get_rng_state()
            z=r.apply('norm',a,g,3,mask)
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            torch.testing.assert_close(z,attenuate(a,g,3,mask),atol=2e-5,rtol=2e-5)
            diag,=r.diagnostics(attenuate)
            self.assertGreater(diag['cosine'],.999)
            self.assertLess(diag['relative_error'],1e-4)
            for i in (16,17):
                r.begin(i,1,10)
                r.apply('norm',a,g,3,mask)
                self.assertEqual(r.cache['norm'][0],1 if i==16 else 17)

    def test_no_diagnostic_effect(self):
        a=torch.randn(128,64)
        g=torch.randn(128,16)
        outputs=[]
        for enabled in (True,False):
            r=RankRidge('edu',1031)
            r.begin(1,1,125)
            r.capture=enabled
            rng=torch.get_rng_state()
            outputs.append(r.apply('norm',a,g,3,None))
            list(r.diagnostics(attenuate))
            self.assertTrue(torch.equal(torch.get_rng_state(),rng))
            self.assertEqual(r.cache['norm'][1].shape,(64,32))
        self.assertTrue(torch.equal(*outputs))

    def test_grid(self):
        grid=tasks_for('smol-rank32-TEST0001')
        self.assertCountEqual(grid,ATTEN)
        self.assertTrue(all(x[2] for x in grid[:40]))
        for work,case,alpha,schedule,site in grid:
            net=Graph(True) if work=='ogbg' else Text(work=='wmt',True)
            r=RankRidge(work,1031)
            handles=attach(net,work,alpha,site,r)
            opt=Transport(net,case,100)
            for i in (1,8):
                r.begin(i,2,10)
                row=update(net,opt,work,[batch(work),batch(work)],0)
                self.assertEqual(row['raw_ratio'],0)
                if alpha:
                    self.assertFalse(torch.stack(r.checks).any())
                    diags=list(r.diagnostics(attenuate))
                    self.assertTrue(diags)
                    json.dumps(diags,allow_nan=False)
                    if site=='shared':self.assertTrue(any(d['edge'].endswith('.skip') for d in diags))
            for h in handles:h.remove()
