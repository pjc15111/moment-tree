"""Generate the five single-GPU #46 runs. No torch imports on the login node."""
from pathlib import Path

MODE = 'leaders-five'
CASES = ('soap46', 'head3', 'weak', 'dense16', 'split8')


BRAKES=('stop375','damping','relative','compensate','lr_decay','cap')
FIXED = {
    # SOAP enabled, geometry applied to the correction, relative strength
    'soap-polar30': (True,'polar',.30),
    'muon-polar30': (False,'polar',.30),
    'muon-control': (False,'none',0.),
    'soap-plain30': (True,'plain',.30),
    'muon-plain30': (False,'plain',.30),
    'soap-polar50': (True,'polar',.50),
}
RIDGE = {f'ridge-a{a:g}-lr{lr:g}':(a,lr)
         for lr in (1.,.75,1.25,.5,1.5) for a in (0.,3.,1.,10.,.3,30.)}
MODES = {MODE: CASES, 'leaders-ridge':tuple(RIDGE), 'leaders-fixed':tuple(FIXED), 'leaders-match':('match2','match4','cap4'), 'leaders-scope':('block1','block2','block4'), 'leaders-replay':('replay32',), 'leaders-ffn':('ffn16',), 'leaders-brakes':BRAKES, 'leaders-cov': ('dense8th16', 'dense8th32')}


def generate(base, case, replace, mode=MODE):
    if case not in MODES[mode]:
        raise ValueError(case)
    s = replace(base, "case='r46-b524288-lr1-a0', mode='leaders-credit'",
                f"case={case!r}, mode='{mode}'")
    s = replace(s, "'STOP_STEP': '125'", "'STOP_STEP': '2690'")
    cfg = dict(arm=case, alpha=3. if case=='head3' else 0., steps=2690,
               batch_tokens=524288, lr_scale=1., rate=1.)
    helper = None
    init = "candidate = None"
    if mode=='leaders-ridge':
        alpha,lr=RIDGE[case]
        cfg.update(alpha=alpha,lr_scale=lr,rate=lr)
        s=replace(s,"attach_residual(model.proj, CREDIT['alpha'])","")
        helper='leader_ridge_gpu.py'
        init="candidate = StackRidge(model, CREDIT['alpha'])"
        marker='    for name, p in model.named_parameters():\n        assert p.grad is not None'
        s=replace(s,marker,'    candidate.check(len(inputs) // mbs)\n'+marker)
    fixed=mode=='leaders-fixed'
    if fixed:
        soap,geometry,strength=FIXED[case]
        cfg.update(soap=soap,geometry=geometry,strength=strength)
        if not soap:
            s=replace(s,'SOAP_OFF = int(SETTINGS.get("SOAP_OFF", 0))','SOAP_OFF = 1')
    scoped=mode in ('leaders-scope','leaders-match') or (fixed and strength>0)
    if scoped or mode in ('leaders-brakes','leaders-ffn'):
        cfg.update(sample_divisor=8,gain=16.,mu_start=.85)
        if case=='ffn16':cfg['ffn_only']=True
        if case=='stop375':cfg['stop_after']=375
        if case in ('relative','damping'):cfg['relative']=.4
        if case=='cap':cfg['relative']=.75
        if case=='damping':cfg.update(gain=0.,sample_divisor=0)
        helper='leader_transport_gpu.py'
        init='candidate = Brakes(model, optimizer2, CREDIT)'
        if scoped:
            if case.startswith('match'):cfg['match_norm']=True
            if case=='cap4':cfg.update(relative=.75,cap=True)
            cfg.update(span=2 if fixed else int(case[-1]),schedule='fixed' if fixed else 'compensate')
            init='candidate = BlockCovariance(model, optimizer2, CREDIT)'
            if fixed:
                cfg['gain']=strength
                init='candidate = FixedTransport(model, optimizer2, CREDIT)'
        loop='    for i in range(len(inputs) // mbs):'
        s=replace(s,loop,"""    sampled = candidate.start(SEED, step, len(inputs) // mbs)
    for i in range(len(inputs) // mbs):
        candidate.collect = i in sampled""")
        s=replace(s,'    set_hparams(step)\n','    set_hparams(step)\n    candidate.prepare()\n')
        anchor='    for opt in optimizers:\n        opt.step()'
        s=replace(s,anchor,anchor+'\n    candidate.finish()')
        anchor='    for row in [*micro_rows,summary]:'
        s=replace(s,anchor,'    summary.update(candidate.diagnostics(), cov_microbatches=sorted(sampled))\n'+anchor)
        if fixed or case=='damping':
            anchor='                        update = muon_update(momentum_update)'
            s=replace(s,anchor,anchor+'\n                        update = candidate.adjust(p, update, group["mu"])')
        else:
            anchor='                    momentum_update = grad.lerp(state["momentum"], group["mu"])'
            s=replace(s,anchor,anchor+'\n                    momentum_update = candidate.adjust(p, momentum_update, group["mu"])')
    if mode=='leaders-replay':
        cfg.update(window=32,gain=1.)
        helper='leader_replay.py'
        init='candidate = PairedReplay(model, optimizer2, CREDIT)'
        loop='    for i in range(len(inputs) // mbs):'
        s=replace(s,loop,'    candidate.start(SEED, step, len(inputs) // mbs)\n'+loop)
        s=replace(s,'        loss.backward()','        candidate.capture(i)\n        loss.backward()\n        candidate.release()')
        anchor='    set_hparams(step)\n'
        s=replace(s,anchor,anchor+'    candidate.prepare(inputs, targets, mbs)\n')
        anchor='                    momentum_update = grad.lerp(state["momentum"], group["mu"])'
        s=replace(s,anchor,anchor+'\n                    momentum_update = candidate.adjust(p, momentum_update, group["mu"])')
        anchor='    for row in [*micro_rows,summary]:'
        s=replace(s,anchor,'    summary.update(candidate.diagnostics())\n'+anchor)
    if case == 'weak':
        cfg.update(scope='all', power=.125, ridge=.1, refresh=16)
        helper = 'leader_gram_gpu.py'
        init = 'candidate = ActivationMuon(model, CREDIT, muon_update)'
        s = replace(s, '                        update = muon_update(momentum_update)',
                    '                        update = candidate.update(p, momentum_update)')
        s = replace(s, '    set_hparams(step)\n',
                    '    candidate.prepare(batch_size)\n    set_hparams(step)\n')
    if case.startswith('dense') or case == 'split8':
        anchor = '                    momentum_update = grad.lerp(state["momentum"], group["mu"])'
        if case.startswith('dense'):
            cfg.update(gain=float(case[-2:]))
            if mode == 'leaders-cov':
                cfg.update(sample_divisor=8)
                loop='    for i in range(len(inputs) // mbs):'
                s=replace(s, loop, """    sampled = candidate.sample(SEED, step, len(inputs) // mbs)
    for i in range(len(inputs) // mbs):
        candidate.collect = i in sampled""")
                s=replace(s, '    for row in [*micro_rows,summary]:',
                          '    summary["cov_microbatches"] = sorted(sampled)\n    for row in [*micro_rows,summary]:')
            helper = 'leader_transport_gpu.py'
            init = 'candidate = NanoTransport(model, optimizer2, CREDIT)'
            s = replace(s, '    set_hparams(step)\n',
                        '    set_hparams(step)\n    candidate.prepare()\n')
            proposal = 'candidate.adjust(p, momentum_update, group["mu"])'
        else:
            cfg.update(variant='split', rank=8, window=1, strength=0.)
            helper = 'leader_horizon_gpu.py'
            init = 'candidate = Horizon(model, CREDIT)\ncandidate.lag = -2  # disable diagnostic SVD snapshots'
            proposal = 'candidate.momentum(p, grad, momentum_update)'
        # Keep SOAP's rotation and normalization downstream of the new proposal.
        s = replace(s, anchor, anchor+'\n                    momentum_update = '+proposal)
    a = s.index('CREDIT = {')
    s = s[:a]+'CREDIT = '+repr(cfg)+s[s.index('\n',a):]
    code = Path(__file__).with_name(helper).read_text() if helper else ''
    if scoped or mode in ('leaders-brakes','leaders-ffn'):
        code+='\n'+Path(__file__).with_name('leader_brakes.py').read_text()
    if scoped:
        code+='\n'+Path(__file__).with_name('leader_scope_gpu.py').read_text()
    if fixed and scoped:
        code+='\n'+Path(__file__).with_name('leader_fixed_gpu.py').read_text()
    soap_check='assert not optimizer2.soap_params' if fixed and not soap else 'assert optimizer2.soap_params'
    marker = 'optimizers = [optimizer1, optimizer2, optimizer3]'
    s = replace(s, marker, code+'\n'+soap_check+'\n'+init+'\n'+marker)

    # The pinned fork loader omits new histories and can cast optimizer tensors.
    a = s.index('_fork_start = 0')
    b = s.index('def batch_clock():', a)
    s = s[:a]+Path(__file__).with_name('leader_five_state.py').read_text()+'\n'+s[b:]
    a = s.index('    if FORK_SAVE_PATH and step == FORK_DUMP_STEP:')
    b = s.index('    # --------------- VALIDATION SECTION', a)
    s = s[:a]+s[b:]
    s = replace(s, '    if should_validate:', '    if should_validate and step > _fork_start:')
    s = replace(s, 'with open("metrics.jsonl","a") as out:',
                'with open(os.environ["MT_VAL_LOG"],"a") as out:')
    s = replace(s, '    if step >= STOP_STEP:\n        break',
                '''    if step >= stage_end:
        if step < STOP_STEP:
            save_stage(step)
        break''')
    s = replace(s, '    batch_file.flush()', '''    batch_file.flush()
    print(json.dumps(summary, allow_nan=False), file=updates_file, flush=True)''')
    return replace(s, 'batch_file.close()', 'updates_file.close()\nbatch_file.close()')
