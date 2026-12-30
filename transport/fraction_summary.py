"""Read once per task. Select LR on seeds 3200–3203, report 3204–3207 separately."""
from collections import Counter,defaultdict
import json,sys
from pathlib import Path
from statistics import mean
from fraction_plan import GRID,WORK,SEEDS,RULES,RATES


def read(root):
    results=defaultdict(dict)
    states=Counter()
    for file in root.glob('[0-9][0-9][0-9][0-9].jsonl'):
        i=int(file.stem)
        w,seed,scale,kind,v=GRID[i]
        metric='map' if w=='ogbg' else 'val'
        state='partial'
        last=None
        for line in file.read_text().splitlines(keepends=True):
            if not line.endswith('\n'):break
            r=json.loads(line)
            assert (r['task'],r['work'],r['seed'],r['scale'],r['rule'],r['value'])==(i,w,seed,scale,kind,v)
            if r['event']!='eval':
                if r['event']!='start':state=r['event']
                continue
            score=r[metric]
            if score is None:continue
            t=r['seconds']
            results[w,str(r['step']),kind,v,scale][seed]=score
            if last and last[0]<3000<=t:
                fraction=(3000-last[0])/(t-last[0])
                results[w,'50min',kind,v,scale][seed]=last[1]+fraction*(score-last[1])
            last=t,score
        states[state]+=1
    states['unseen']=len(GRID)-sum(states.values())
    return states,results


def choose(data,w,end,kind,v):
    options=[]
    for rate in RATES:
        byseed=data.get((w,end,kind,v,rate),{})
        if all(s in byseed for s in SEEDS[:4]):
            tune=mean(byseed[s] for s in SEEDS[:4])
            options.append((tune,rate,byseed))
    if not options:return None
    select=max if w=='ogbg' else min
    tune,rate,scores=select(options,key=lambda x:x[0])
    held=[scores[s] for s in SEEDS[4:] if s in scores]
    return len(options),rate,tune,len(held),mean(held) if len(held)==4 else None


if __name__=='__main__':
    root=Path(sys.argv[1])
    if not root.is_dir():raise SystemExit('Missing result directory')
    states,data=read(root)
    print(dict(states))
    print('Scores are provisional where rates < 8. Graph mAP higher is better, text loss lower is better.')
    print('Work    Target     Rule   Value   Rates   LR×      Tune    Held    Confirm')
    for w in WORK:
        for end in (sys.argv[2:] or ['50min','512','2048','8192','16384']):
            for kind,v in RULES:
                row=choose(data,w,end,kind,v)
                if not row:continue
                n,rate,tune,count,confirm=row
                score='-' if confirm is None else f'{confirm:.5f}'
                print(f'{w:<7} {end:<10} {kind:<5} {v:5g} {n:7} {rate:6g} {tune:9.5f} {count:7} {score:>10}')
