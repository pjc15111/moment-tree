import unittest
from collections import Counter
from fraction import FIT,History,FractionSF,GRID,WORK,Transport,Text,torch,np
from fraction_plan import RULES


class FractionTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(Counter(w for w,*_ in GRID),{w:512 for w in WORK})
        for i in range(0,len(GRID),len(WORK)*len(RULES)):
            group=GRID[i:i+len(WORK)*len(RULES)]
            self.assertEqual(len({(seed,scale) for _,seed,scale,*_ in group}),1)
            self.assertEqual({(w,r,v) for w,_,_,r,v in group},{(w,r,v) for w in WORK for r,v in RULES})

    def test_coefficients(self):
        for key,weights in FIT['weights'].items():
            a=float(key)
            worst=0
            for first in range(0,1000000,25000):
                k=np.arange(first,first+25000,dtype=float)
                exact=(k+1)**a-k**a
                est=(np.asarray(FIT['decay'])[None,:]**k[:,None])@weights
                worst=max(worst,float(abs(est/exact-1).max()))
            print('alpha',a,'maximum relative kernel error',worst)
            self.assertLess(worst,.01)

    def test_history(self):
        z=torch.randn(1024,8,generator=torch.Generator().manual_seed(8))
        for kind,a in RULES:
            if kind!='frac':continue
            h=History(a)
            for i,x in enumerate(z,1):
                y=h.push(x)
                if i in (1,2,3,16,128,1024):
                    weights=torch.arange(i+1,dtype=torch.float64).pow(a).diff().flip(0)
                    exact=weights@z[:i].double()/i**a
                    self.assertLess(float((y-exact).abs().max()),.003)

    def test_selection(self):
        from fraction_summary import choose,read
        from fraction_plan import SEEDS
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        with TemporaryDirectory() as tmp:
            for i,(work,seed,rate,kind,value) in enumerate(GRID):
                if work not in ('nano','ogbg') or kind!='sf' or value!=.9:continue
                with (Path(tmp)/f'{i:04}.jsonl').open('w') as f:
                    for sec,step in [(2700,512),(3300,1024)]:
                        score=rate if seed in SEEDS[:4] else -rate
                        print(json.dumps(dict(work=work,task=i,seed=seed,scale=rate,rule=kind,value=value,
                              event='eval',seconds=sec,step=step,val=score+step,map=score)),file=f)
            _,data=read(Path(tmp))
            self.assertEqual(choose(data,'nano','50min','sf',.9),(8,.125,768.125,4,767.875))
            self.assertEqual(choose(data,'ogbg','512','sf',.9),(8,3.,3.,4,-3.))

    def test_native_match(self):
        from copy import deepcopy
        a=Text(tiny=True)
        b=deepcopy(a)
        o=Transport(a,'sf',8000)
        p=FractionSF(b,'edu','sf',.9,1.)
        for i in range(10):
            o.begin()
            p.begin()
            for x,y in zip(a.parameters(),b.parameters()):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
                x.grad=y.grad=torch.randn_like(x)
            o.step(1.)
            p.step(1.)
            for x,y in zip(a.parameters(),b.parameters()):
                torch.testing.assert_close(x,y,rtol=0,atol=0)

if __name__=='__main__':unittest.main()
