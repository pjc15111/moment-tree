"""Normalized ridge residual at the input to the final linear projection."""
import torch


@torch.no_grad()
def ridge_upstream(x, gradient, alpha, *, restore=True):
    if not alpha:
        return gradient
    # For fixed activations X the batch-space filter commutes with right
    # multiplication by the head. Never form a tokens x vocabulary residual.
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    a = x.reshape(-1, x.size(-1)).to(dtype)
    g = gradient.reshape(len(a), gradient.size(-1)).to(dtype)
    gram = a.T @ a
    rho = torch.linalg.eigvalsh(gram)[-1].clamp_min(1e-12)
    gram.diagonal().add_(rho / alpha)
    v = g - a @ torch.linalg.solve(gram, a.T @ g)
    if restore:
        v = v * (g.norm() / v.norm().clamp_min(1e-20))
    return v.reshape_as(gradient).to(gradient.dtype)


def attach_residual(head, alpha, *, restore=True):
    if not alpha:
        return
    def on_input(module, args):
        h = args[0]
        if torch.is_grad_enabled() and h.requires_grad:
            frozen = h.detach()
            h.register_hook(lambda g: ridge_upstream(frozen, g, alpha, restore=restore))
    return head.register_forward_pre_hook(on_input)
