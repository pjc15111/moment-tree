"""Standard-library-only manifest for the CPU fractional Schedule-Free screen."""
import csv,sys
from itertools import product

# sequences/graphs, sequence length, Schedule-Free warmup updates
WORK={'nano':(8,64,480),'edu':(1,128,120),'wmt':(1,256,120),'ogbg':(64,0,480)}
RATES=(1.,.5,2.,.25,1.5,.75,3.,.125)
SEEDS=tuple(range(3200,3208))
RULES=[('sf',.9),('frac',.25),('frac',.5),('frac',.75),('sf',.8),('sf',.95),('frac',.125),('frac',1.)]
SECONDS=3300
# Every array contains every workload and covers all seeds and rules.
GRID=[(w,seed,rate,kind,value) for rate,seed,w,(kind,value) in product(RATES,SEEDS,WORK,RULES)]
assert len(set(GRID))==len(GRID)==2048

if __name__=='__main__':
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('task work seed lr_scale rule beta_or_alpha split batch length warmup seconds offset index'.split())
    for i,row in enumerate(GRID):
        out.writerow([i,*row,'tune' if row[1]<3204 else 'confirm',*WORK[row[0]],SECONDS,i//512*512,i%512])
