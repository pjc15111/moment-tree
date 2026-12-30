"""Generate a single-GPU Tau arm using the existing #46 timing harness."""
from pathlib import Path

MODES=('leaders-tau','leaders-tau-smoke')
CASES={'muon':None,'norm':(0.,0.),'half':(.5,.1),'one':(1.,1.)}


def adapt(s,case,replace):
    # Use the raw-momentum option on all hidden matrices, including controls.
    s=replace(s,'SOAP_OFF = int(SETTINGS.get("SOAP_OFF", 0))','SOAP_OFF = 1')
    if case=='muon':
        return s
    helper=Path(__file__).with_name('leader_tau_ffn.py').read_text()
    s=replace(s,'# create the optimizer(s)',helper+'\n# create the optimizer(s)')
    s=replace(s,'optimizers = [optimizer1, optimizer2, optimizer3]',
              f'optimizer2.tau = TauFFN(model,*{CASES[case]!r})\noptimizers = [optimizer1, optimizer2, optimizer3]')
    s=replace(s,'        world_size = dist.get_world_size()\n        rank = dist.get_rank()\n        for group in self.param_groups:',
              '''        world_size = dist.get_world_size()
        rank = dist.get_rank()
        assert world_size==1
        tau_updates=self.tau.directions(self)
        for group in self.param_groups:''')
    return replace(s,'                        update = muon_update(momentum_update)',
                   '                        update = tau_updates.pop(p) if p in tau_updates else muon_update(momentum_update)')


def build_tau(base,mode,case,replace):
    smoke=mode.endswith('-smoke')
    origin='leaders-credit-smoke' if smoke else 'leaders-credit'
    key='r46-b524288-lr1-a0'
    s=replace(base,f"case='{key}', mode='{origin}'",f"case={case!r}, mode={mode!r}")
    return adapt(s,case,replace)
