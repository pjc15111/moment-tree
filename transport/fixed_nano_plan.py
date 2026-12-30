"""One independent Slurm task per mini Nano arm, depth and seed."""
import csv
import sys
from fixed_plan import CASES

STEPS=4096
ARMS=[('soap46','reference',0.)]+CASES
GRID=[(seed,depth,*arm) for arm in ARMS for seed in range(1200,1203) for depth in (2,4)]
assert len(GRID)==len(set(GRID))==204

if __name__=='__main__':
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['task','seed','depth','case','geometry','strength','steps'])
    for i,row in enumerate(GRID):out.writerow([i,*row,STEPS])
