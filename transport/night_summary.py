"""Read a mounted smol-night release. Keep full and short validation distinct."""
import json
from pathlib import Path
import sys
from statistics import median
from night_plan import tasks_for,SEED,MATCH,SECONDS


def summary(root):
    rank32=root.name.startswith('smol-rank32-')
    extra=' Active_s/step CheckStep Cosine RelError CheckSec' if rank32 else ''
    yield ('ID Work Case Alpha Schedule Site GPU State Step FixedFull HourFull Wall3000probe'+extra).split()
    for i,(work,case,alpha,schedule,site) in enumerate(tasks_for(root.name)):
        d=root/str(i)
        f=d/'metrics.jsonl'
        rows=[]
        if f.exists():
            for line in f.read_text().splitlines(keepends=True):
                if line.endswith('\n'):
                    row=json.loads(line)
                    assert (row['task'],row['work'],row['case'],row['alpha'],row['schedule'],row['site'],row['seed'])==(i,work,case,alpha,schedule,site,SEED)
                    rows.append(row)
        last=rows[-1] if rows else {}
        complete=(d/'complete').exists()
        state='done' if complete else 'error' if 'error' in last else 'partial' if d.exists() else 'unseen'
        key='map' if work=='ogbg' else 'val_loss'
        def fmt(x):
            return f'{x:.2%}' if key=='map' else f'{x:.5f}'
        fixed=hour=wall='-'
        probes=[]
        for r in rows:
            if 'error' in r:continue
            if r['full']:
                if r['step']==MATCH[work]:fixed=fmt(r[key])
                if complete and r['elapsed']>=SECONDS:hour=fmt(r[key])
            else:probes.append(r)
        for l,r in zip(probes,probes[1:]):
            if l['wall']<=3000<=r['wall']:
                frac=(3000-l['wall'])/(r['wall']-l['wall'])
                wall=fmt(l[key]+frac*(r[key]-l[key]))
        diagnostics=[]
        if rank32:
            file=d/'fidelity.jsonl'
            checks=[]
            if file.exists():
                checks=[json.loads(line) for line in file.read_text().splitlines(keepends=True)
                        if line.endswith('\n')]
            samples=[r for r in checks if 'edge' in r]
            checkpoint=samples[-1]['step'] if samples else '-'
            def mid(key):
                values=[r[key] for r in samples if r['step']==checkpoint and r[key] is not None]
                return f'{median(values):.4f}' if values else '-'
            measured=[r for r in rows+checks if 'error' not in r and (r['active_alpha'] or not alpha)]
            speed=max(measured,key=lambda r:r['step'],default=None)
            if speed and not last:last=speed
            diagnostics=[f"{speed['elapsed']/speed['step']:.4f}" if speed else '-',checkpoint,
                         mid('cosine'),mid('relative_error'),
                         f"{sum(r.get('diagnostic_seconds',0) for r in checks):.2f}"]
        gpu=last.get('gpu','-').replace('NVIDIA ','')
        yield list(map(str,[i,work,case,alpha,schedule,site,gpu,state,last.get('step','-'),fixed,hour,wall,*diagnostics]))


if __name__=='__main__':
    root=Path(sys.argv[1])
    if not root.is_dir():raise SystemExit('Missing result directory')
    rows=list(summary(root))
    widths=[max(map(len,col)) for col in zip(*rows)]
    for row in rows:print('  '.join(x.ljust(w) for x,w in zip(row,widths)))
