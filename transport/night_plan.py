"""Full-size internal workload screen. One independent training hour per task."""
import csv
import sys

SEED=1031
SECONDS=3600
MATCH={'edu':1250,'wmt':4000,'ogbg':16000}
EARLY={work:steps//10 for work,steps in MATCH.items()}
PAIRS=[(work,'sf','sf-history') for work in MATCH]
SCHEDULES=[(3,'early'),(.03,'constant'),(.1,'constant'),(.3,'constant'),(3,'constant')]
def sites(work):
    return ('head','full') if work=='ogbg' else ('head','full','shared')

TASKS=[]
for work,base,transport in PAIRS:
    arms=[(0,'off','none')]+[(a,t,s) for a,t in SCHEDULES for s in sites(work)]
    TASKS.extend((work,c,a,t,s) for a,t,s in arms for c in (base,transport))
assert len(TASKS)==len(set(TASKS))==86


# Get controls and early placement comparisons across all workloads first.
ATTEN=[(w,'sf',0,'off','none') for w in MATCH]
ATTEN.extend((w,'sf',a,t,s) for a,t in SCHEDULES for w in MATCH
             for s in ('full','shared','head') if s in sites(w))
assert len(ATTEN)==43 and set(ATTEN)=={r for r in TASKS if r[1]=='sf'}


def tasks_for(run):
    if run.startswith("smol-rank32-"):return ATTEN[3:]+ATTEN[:3]
    return ATTEN if run.startswith('smol-atten-') else TASKS


def cap(work,case):
    # Both uncapped text transport recipes failed in round one.
    return .30 if case in ('sf-history','mix-combined') and work!='ogbg' else None


if __name__=='__main__':
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('task work case alpha schedule site last_active cap seed sample_step seconds'.split())
    for i,(w,c,a,t,s) in enumerate(tasks_for(sys.argv[1] if len(sys.argv)>1 else '')):
        out.writerow([i,w,c,a,t,s,EARLY[w] if t=='early' else None,cap(w,c),SEED,MATCH[w],SECONDS])
