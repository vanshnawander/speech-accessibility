"""Exact batched TDT dynamic programming on reduced log probabilities.

Uses an analytic forward/backward alignment calculation rather than retaining
an autograd graph for every anti-diagonal. Mirrors the zero-sigma native TDT
objective in Transformers 5.16.1, with mean target-normalized reduction.
"""


def batched_tdt_loss(blank, label, duration, time_lengths, target_lengths, values):
    """Return mean(-log transcript probability / transcript length), padding excluded."""
    import torch
    need_gradients = torch.is_grad_enabled() and any(
        value.requires_grad for value in (blank, label, duration))

    class Alignment(torch.autograd.Function):
        """Calculate alignment posteriors for exact derivatives of log probabilities."""
        @staticmethod
        def forward(ctx, blanks, labels, durations):
            batch, frames, states = blanks.shape
            device = blanks.device
            times = torch.as_tensor(time_lengths, device=device, dtype=torch.long)
            targets = torch.as_tensor(target_lengths, device=device, dtype=torch.long)
            if times.shape != (batch,) or targets.shape != (batch,) or (times < 1).any() or (times > frames).any() or (targets < 1).any() or (targets >= states).any():
                raise ValueError('Invalid TDT lengths')
            if not values or 0 not in values or not any(v > 0 for v in values) or any(v < 0 for v in values):
                raise ValueError('TDT durations require zero and positive transitions')
            negative = blanks.new_tensor(float('-inf'))
            alpha = torch.full_like(blanks, float('-inf'))
            alpha[:, 0, 0] = 0.
            for diagonal in range(1, frames+states-1):
                u = torch.arange(max(0, diagonal-frames+1), min(diagonal+1, states), device=device)
                t = diagonal-u
                arcs = []
                for i, delta in enumerate(values):
                    prior = (t-delta).clamp(min=0)
                    valid = t >= delta
                    if delta > 0:
                        arc = alpha[:, prior, u]+blanks[:, prior, u]+durations[:, prior, u, i]
                        arcs.append(torch.where(valid[None], arc, negative))
                    before = (u-1).clamp(min=0)
                    arc = alpha[:, prior, before]+labels[:, prior, before.clamp(max=states-2)]+durations[:, prior, before, i]
                    arcs.append(torch.where((valid & (u > 0))[None], arc, negative))
                alpha[:, t, u] = torch.logsumexp(torch.stack(arcs), dim=0)
            indices = torch.arange(batch, device=device)
            terminal = []
            for i, delta in enumerate(values):
                if delta > 0:
                    t = (times-delta).clamp(min=0)
                    arc = alpha[indices,t,targets]+blanks[indices,t,targets]+durations[indices,t,targets,i]
                    terminal.append(torch.where(times >= delta, arc, negative))
            probability = torch.logsumexp(torch.stack(terminal), dim=0)
            if not torch.isfinite(probability).all():
                raise RuntimeError('Nonfinite TDT transcript probability')
            if not need_gradients:
                return (-probability/targets).mean()
            beta = torch.full_like(alpha, float('-inf'))
            for diagonal in range(frames+states-2, -1, -1):
                u = torch.arange(max(0, diagonal-frames+1), min(diagonal+1, states), device=device)
                t = diagonal-u
                arcs = []
                for i, delta in enumerate(values):
                    target_t = t+delta
                    clipped = target_t.clamp(max=frames-1)
                    within = (target_t[None] < times[:,None]) & (u[None] <= targets[:,None])
                    if delta > 0:
                        arc = blanks[:,t,u]+durations[:,t,u,i]+beta[:,clipped,u]
                        arcs.append(torch.where(within, arc, negative))
                        last = (target_t[None] == times[:,None]) & (u[None] == targets[:,None])
                        arcs.append(torch.where(last, blanks[:,t,u]+durations[:,t,u,i], negative))
                    next_u = (u+1).clamp(max=states-1)
                    arc = labels[:,t,u.clamp(max=states-2)]+durations[:,t,u,i]+beta[:,clipped,next_u]
                    arcs.append(torch.where(within & (u[None] < targets[:,None]), arc, negative))
                beta[:,t,u] = torch.logsumexp(torch.stack(arcs), dim=0)
            grad_blank = torch.zeros_like(blanks)
            grad_label = torch.zeros_like(labels)
            grad_duration = torch.zeros_like(durations)
            for i, delta in enumerate(values):
                count = frames-delta
                if count > 0:
                    if delta > 0:
                        posterior = torch.exp(alpha[:,:count]+blanks[:,:count]+durations[:,:count,:,i]+beta[:,delta:]-probability[:,None,None])
                        grad_blank[:,:count] -= posterior
                        grad_duration[:,:count,:,i] -= posterior
                    posterior = torch.exp(alpha[:,:count,:-1]+labels[:,:count]+durations[:,:count,:-1,i]+beta[:,delta:,1:]-probability[:,None,None])
                    grad_label[:,:count] -= posterior
                    grad_duration[:,:count,:-1,i] -= posterior
                if delta > 0:
                    t = (times-delta).clamp(min=0)
                    posterior = torch.where(times >= delta,
                        torch.exp(alpha[indices,t,targets]+blanks[indices,t,targets]+durations[indices,t,targets,i]-probability), 0.)
                    grad_blank[indices,t,targets] -= posterior
                    grad_duration[indices,t,targets,i] -= posterior
            scale = 1/(batch*targets.to(blanks.dtype))
            ctx.save_for_backward(grad_blank*scale[:,None,None], grad_label*scale[:,None,None],
                                  grad_duration*scale[:,None,None,None])
            return (-probability/targets).mean()

        @staticmethod
        def backward(ctx, output_grad):
            return tuple(gradient*output_grad for gradient in ctx.saved_tensors)

    return Alignment.apply(blank, label, duration)
