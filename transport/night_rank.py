"""Cached activation subspaces independent of optimizer state."""
import torch


class RankRidge:
    def __init__(self, work, seed, rank=32, interval=16):
        self.rank, self.interval, self.seed = rank, interval, seed
        self.cache = {}
        self.samples = {}
        self.checks = []
        if work == 'ogbg':
            self.watch = {'readout', 'steps.0.0.0', 'steps.2.1.0', 'steps.4.2.0'}
        else:
            self.watch = {'norm', 'blocks.0.self_att.q', 'blocks.1.ff.2',
                          'blocks.1.ff.2.skip', 'blocks.0.self_att.out.skip'}
            if work == 'wmt':
                self.watch.update({'encnorm', 'encoder.1.ff.2', 'blocks.1.cross.out'})

    def begin(self, step, micros, early):
        self.step = step
        self.capture = step in (1, 8, 16, 32, early, 2*early) or step % 500 == 0
        self.remaining = dict.fromkeys(self.watch, micros if step != 1 else 1)
        self.checks.clear()
        self.samples.clear()

    def basis(self, a):
        # Randomized range finder on the first microbatch, plus two subspace
        # iterations. Local RNG keeps dropout and the training stream unchanged.
        gen = torch.Generator(device=a.device).manual_seed(self.seed + self.step)
        k = min(self.rank, *a.shape)
        x = a.float()
        v = torch.randn(len(x), k, device=x.device, generator=gen)
        q = torch.linalg.qr(x.T @ v, mode='reduced').Q
        for _ in range(2):
            q = torch.linalg.qr(x.T @ (x @ q), mode='reduced').Q
        z = x @ q
        peak = torch.linalg.eigvalsh(z.T @ z)[-1].clamp_min(1e-12)
        return q.to(torch.bfloat16 if a.is_cuda else torch.float32), peak

    @torch.no_grad()
    def apply(self, name, x, g, alpha, mask):
        a = x.reshape(-1, x.size(-1))
        if mask is not None:
            a = a * mask.reshape(-1, 1)
        # Residual and branch use the same projection features and basis.
        key = name.removesuffix('.skip')
        if key not in self.cache or self.step - self.cache[key][0] >= self.interval:
            self.cache[key] = (self.step, *self.basis(a))
        born, q, peak = self.cache[key]
        z = a.to(q.dtype) @ q
        b = g.reshape(len(a), -1)
        gram = z.float().T @ z.float()
        gram.diagonal().add_(peak / alpha)
        rhs = (z.T @ b.to(q.dtype)).float()
        weights, info = torch.linalg.solve_ex(gram, rhs)
        self.checks.append(info)
        change = z @ weights.to(q.dtype)
        result = (b.float() - change.float()).reshape_as(g).to(g.dtype)
        if self.capture and name in self.remaining:
            self.remaining[name] -= 1
            if self.remaining[name] == 0:
                self.samples[name] = (x, g.detach(), result, alpha, mask, self.step-born)
        return result

    @torch.no_grad()
    def diagnostics(self, exact):
        # Run after the timed update. Compare the actual emitted corrections
        # on identical local features and incoming gradients, not end-to-end.
        for name, (x, g, result, alpha, mask, age) in self.samples.items():
            ref = g.float() - exact(x, g, alpha, mask).float()
            got = g.float() - result.float()
            rn, gn = ref.norm(), got.norm()
            yield dict(edge=name, age=age, reference_norm=float(rn), approx_norm=float(gn),
                       cosine=float((ref*got).sum()/(rn*gn)) if rn and gn else None,
                       relative_error=float((ref-got).norm()/rn) if rn else None)
        self.samples.clear()
