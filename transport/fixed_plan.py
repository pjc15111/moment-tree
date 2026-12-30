CASES=[(c,'control',0.) for c in ('sf','mix','muon')]
CASES += [(c,g,s) for c in ('sf-history','sf-x1','mix-slow','muon-match2')
          for g in ('plain','polar') for s in (.03,.1,.3,-.03,-.1,-.3)
          if s>0 or c=='sf-x1']
TASKS=[(w,*case) for case in CASES for w in ('wmt','edu','ogbg')]
assert len(set(TASKS))==99
SEED=1030

if __name__=='__main__':
    import csv,sys
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['task','work','case','geometry','strength','seed'])
    for i,row in enumerate(TASKS):out.writerow([i,*row,SEED])
