"""Build standalone training scripts from pinned Track 3 source snapshots. Standard library only."""
from pathlib import Path
import argparse
import hashlib
import leader_credit
import leader_five
import leader_tau
import json

ROOT = Path(__file__).resolve().parent
TARGET = {44:2750, 45:2720, 46:2690}
MODES = ('leaders-smoke','leaders','leaders-full','leaders-record')


def tasks(mode):
    if mode in leader_five.MODES:
        return list(leader_five.MODES[mode])
    if mode.startswith('leaders-transport'):
        import leader_transport
        return [case for case,_ in leader_transport.grid(mode)]
    if mode.startswith('leaders-gram'):
        import leader_gram
        return [name for name,_ in leader_gram.grid(mode)]
    if mode in leader_tau.MODES:
        return list(leader_tau.CASES)
    if mode in leader_credit.MODES:
        return [name for name,_ in leader_credit.grid(mode)]
    # The #45 tail readout cannot contribute at 250. Exercise its code in smoke.
    records = {'leaders':(44,46), 'leaders-record':(46,)}.get(mode, tuple(TARGET))
    return [f'r{n}-n{k}' for n in records for k in (1,4)]


def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(old)
    return s.replace(old,new)


def build(mode, case, seed, mb):
    if mode in leader_five.MODES:
        base = build('leaders-credit', 'r46-b524288-lr1-a0', seed, mb)
        return leader_five.generate(base, case, replace, mode)
    if mode.startswith('leaders-transport'):
        import leader_transport
        base=build(leader_transport.parent_mode(mode),'muon',seed,mb)
        return leader_transport.generate(base,mode,case,replace)
    if mode.startswith('leaders-gram'):
        import leader_gram
        base=build(mode.replace('-gram','-tau'),'muon',seed,mb)
        return leader_gram.generate(base,mode,case,replace)
    if mode in leader_tau.MODES:
        base=build(mode.replace('-tau','-credit'),'r46-b524288-lr1-a0',seed,mb)
        return leader_tau.build_tau(base,mode,case,replace)
    if mode in leader_credit.MODES:
        base = 'leaders-smoke' if mode.endswith('-smoke') else 'leaders'
        return leader_credit.build_search(build(base,'r46-n1',seed,mb),mode,case,replace)
    if mode not in MODES or case not in tasks(mode) or mb not in (1,2,4,8,16):
        raise ValueError((mode,case,mb))
    n, count = map(int,case[1:].split('-n'))
    meta = json.loads((ROOT/'leaders.json').read_text())[str(n)]
    source = (ROOT/f'leader{n}.txt').read_bytes()
    if hashlib.sha256(source).hexdigest() != meta['sha256']:
        raise ValueError('Upstream source changed')
    s = source.decode()
    stop = {'leaders-smoke':4,'leaders':250,'leaders-record':2675}.get(mode,TARGET[n])
    settings = dict(STOP_STEP=str(stop))
    if n == 46:
        settings.update(ROWFLOOR='1',ROWFLOOR_FROB='0',ROWFLOOR_RHO='1.0',
                        CWD='0.025',CWD_POST='1',TAILEMA_TAU='150',TAILEMA_LAMBDA='0.6')
    # Freeze upstream experiment flags including unused fork/checkpoint hooks.
    s = s.replace('os.environ.get(', 'SETTINGS.get(')
    s = replace(s, 'import os\n', f'import os, json, math\nSETTINGS = {settings!r}\n')
    s = replace(s, 'parser.add_argument("--seed", type=int, default=0)',
                f'parser.add_argument("--seed", type=int, default={int(seed)})')
    s = replace(s, 'mbs = 64', f'mbs = {mb}')
    s = replace(s, 'model.compile(dynamic=False)', '# Eager execution on the project PyTorch build.')
    if mode == 'leaders-smoke':
        s = replace(s,'val_tokens = 20 * 524288','val_tokens = 524288')
    if mode in ('leaders-smoke','leaders'):
        # Persist allocator peaks even on a Python exception before validation.
        s = replace(s,'torch.cuda.set_device(device)', '''torch.cuda.set_device(device)
import atexit
@atexit.register
def write_peak():
    if torch.cuda.is_initialized():
        peak = dict(gpu=torch.cuda.get_device_name(),
                    capacity_gib=torch.cuda.get_device_properties(device).total_memory/2**30,
                    allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        Path("memory.json").write_text(json.dumps(peak))
        print("CUDA peaks", peak, flush=True)
''')
    # Keep the reference implementation untouched for n=1.
    if count > 1:
        helper = (ROOT/'leader_leaves.py').read_text()
        s = replace(s,'# create the optimizer(s)',helper+f'''
leaves = Leaves(model, {count}, _DI_FC_ALPHA)
trainable = [p for _,p in leaves.named(model.named_parameters())]
assert len(leaves.parts) == 24
''')
        s = replace(s,'Muon([(n, p) for n, p in model.blocks.named_parameters() if p.ndim >= 2],',
                    'Muon(leaves.named([(n, p) for n, p in model.blocks.named_parameters() if p.ndim >= 2]),')
        s = replace(s,'        [p for p in model.parameters()],','        trainable,')
        s = replace(s,'== set(model.parameters())','== set(trainable)')
        s = replace(s,'for p in model.parameters():\n    dist.broadcast(p.detach(), 0)',
                    'for p in trainable:\n    dist.broadcast(p.detach(), 0)\nleaves.collapse()')
        # Use the leaf LR everywhere in Muon's step, including radius and decay.
        start = s.index('                    p = params[base_i + rank]')
        end = s.index('                dist.all_gather(',start)
        body = s[start:end].replace('group["lr"]','leaf_lr')
        body = replace(body,'                    p = params[base_i + rank]',
            '''                    p = params[base_i + rank]
                    leaf_lr = group["lr"] / math.sqrt(leaves.count) if p in leaves.outputs else group["lr"]''')
        s = s[:start]+body+s[end:]
        s = replace(s,'    optimizers[0].nesterov_step()','    optimizers[0].nesterov_step()\n    leaves.collapse()')
        s = replace(s,'    set_hparams(step)\n','    leaves.gradients()\n    set_hparams(step)\n')
        s = replace(s,'    model.zero_grad(set_to_none=True)','    leaves.clear()\n    leaves.collapse()\n    model.zero_grad(set_to_none=True)')
    score = 'val_ema_loss' if n==46 else 'val_loss'
    marker = '        print0(f"step:{step}/{train_steps} val_loss:'
    s = replace(s,marker,f'''        if dist.get_rank() == 0:
            result = dict(case={case!r}, mode={mode!r}, seed=SEED, step=step, stop=STOP_STEP,
                          tokens=step*batch_size, val_tokens=val_tokens, score=float({score}),
                          live_loss=float(val_loss), gpus=dist.get_world_size(), microbatch=mbs,
                          gpu=torch.cuda.get_device_name(), peak_gib=torch.cuda.max_memory_allocated()/2**30,
                          reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                          train_seconds=training_time)
            with open("metrics.jsonl","a") as out:
                print(json.dumps(result,allow_nan=False),file=out)
'''+marker)
    license_text = ''.join('# '+line+'\n' for line in (ROOT/'LICENSE').read_text().splitlines())
    return f"# Adapted from {meta['url']}\n"+license_text+s


if __name__ == '__main__':
    import leader_transport
    import leader_gram
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=MODES+tuple(leader_five.MODES)+leader_transport.MODES+leader_gram.MODES+leader_credit.MODES+leader_tau.MODES)
    p.add_argument('case',nargs='?')
    p.add_argument('seed',type=int,nargs='?',default=702)
    p.add_argument('mb',type=int,nargs='?',default=4)
    args = p.parse_args()
    if args.case:
        print(build(args.mode,args.case,args.seed,args.mb))
    else:
        print(*tasks(args.mode),sep='\n')
