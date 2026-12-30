"""Standard library only. Each consecutive triple covers the three workloads."""
WORK = ('wmt','ogbg','edu')
CASES = ('sf','muon','mix','adam','sf-x1','muon-match2','mix-slow','adam-match2',
         'sf-x-1','muon-block1','mix-combined','sf-history','muon-cap2',
         'mix-dual','sf-x0.25','muon-matrix','sf-x-0.25','sf-x2','sf-x-9')
# Put the strongest reference and its paired intervention in the first six slots.
FIRST = {'wmt':('sf','sf-x1'), 'ogbg':('muon','muon-match2'), 'edu':('mix','mix-slow')}
ORDER = {w:FIRST[w]+tuple(c for c in CASES if c not in FIRST[w]) for w in WORK}
TASKS = [(w,ORDER[w][i]) for i in range(len(CASES)) for w in WORK]
assert len(TASKS)==len(set(TASKS))==57
if __name__=='__main__':
    for task in TASKS:print(*task)
