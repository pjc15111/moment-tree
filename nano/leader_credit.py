"""Stdlib-only generator. Patch only the pinned #46 eager baseline."""
from pathlib import Path


MODES = ('leaders-credit','leaders-credit-smoke')
BATCHES = (262144,524288)


def grid(mode):
    if mode not in MODES:
        raise ValueError(mode)
    smoke = mode.endswith('-smoke')
    budget = (2 if smoke else 125)*524288
    for batch in BATCHES:
        for lr in ((1.,) if smoke else (.7,1.,1.3)):
            for alpha in ((0.,1.) if smoke else (0.,.3,1.,3.)):
                name = f'r46-b{batch}-lr{lr:g}-a{alpha:g}'
                yield name,dict(batch_tokens=batch,alpha=alpha,lr_scale=lr,steps=budget//batch)


def build_search(source,mode,case,replace):
    spec = dict(grid(mode))[case]
    smoke=mode.endswith('-smoke')
    root=Path(__file__).resolve().parent
    helper=root/'credit_filter.py'
    if not helper.exists():
        helper=root.parent/'cifar'/'credit_filter.py'
    original='leaders-smoke' if smoke else 'leaders'
    s=replace(source, f"case='r46-n1', mode='{original}'",f"case={case!r}, mode={mode!r}")
    s=replace(s, f"'STOP_STEP': '{4 if smoke else 250}'",f"""'STOP_STEP': '{spec["steps"]}'""")
    s=replace(s,'batch_size = 8 * 64 * 1024',f'batch_size = {spec["batch_tokens"]}')
    s=replace(s,'# Eager execution on the project PyTorch build.','# Eager execution on the project PyTorch build.\n'+helper.read_text()+f'''
CREDIT = {spec!r}
attach_residual(model.proj, CREDIT['alpha'])
assert dist.get_world_size()==1
''')
    # Scale both the flat and decaying branches. The lookahead LR ratio stays fixed.
    s=replace(s,'        group["initial_lr"] = group["lr"]',
              '''        group["lr"] *= CREDIT["lr_scale"]
        group["initial_lr"] = group["lr"]''')
    s=replace(s,'# learning rate schedule: stable then decay','''for _opt in optimizers[0].inner_optimizer:
    for _group in _opt.param_groups:
        _group["power_c"] *= CREDIT["lr_scale"]
# learning rate schedule: stable then decay''')
    s=replace(s,'train_seconds=training_time)', 'train_seconds=training_time, **CREDIT)')
    s=replace(s,'for step in range(_fork_start, train_steps + 1):','''
def batch_clock():
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()

batch_file = open(os.environ.get("MT_BATCH_LOG","batches.jsonl"),"w")
run_started = batch_clock()
for step in range(_fork_start, train_steps + 1):''')
    s=replace(s,'    inputs, targets = next(train_loader)','''    batch_start = batch_clock()
    micro_rows = []
    inputs, targets = next(train_loader)''')
    marker='        loss = model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs])'
    s=replace(s,marker,'        micro_start = batch_clock()\n'+marker)
    s=replace(s,'        loss.backward()','''        loss.backward()
        micro_end = batch_clock()
        micro_tokens = targets[i*mbs:(i+1)*mbs].numel()
        micro_rows.append(dict(kind="microbatch", step=step+1, micro=i+1,
                               seen=step*batch_size+(i+1)*micro_tokens,
                               tokens=micro_tokens, loss=loss.item()/micro_tokens,
                               batch_seconds=micro_end-micro_start, elapsed=micro_end-run_started))''')
    marker='    if TRAIN_PROGRESS_INTERVAL > 0 and (step + 1) % TRAIN_PROGRESS_INTERVAL == 0:'
    s=replace(s,marker,'''    batch_end = batch_clock()
    assert sum(r["tokens"] for r in micro_rows)==batch_size
    summary = dict(kind="train", step=step+1, seen=(step+1)*batch_size, tokens=batch_size,
                   loss=sum(r["tokens"]*r["loss"] for r in micro_rows)/batch_size,
                   batch_seconds=batch_end-batch_start, elapsed=batch_end-run_started,
                   learning_rates=[g["lr"] for opt in optimizers[0].inner_optimizer for g in opt.param_groups])
    for row in [*micro_rows,summary]:
        print(json.dumps(row,allow_nan=False),file=batch_file)
    batch_file.flush()
'''+marker)
    return replace(s,'dist.destroy_process_group()', 'batch_file.close()\ndist.destroy_process_group()')
