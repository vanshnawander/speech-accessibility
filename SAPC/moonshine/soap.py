"""Blocked SOAP optimizer: Adam run in a rotated ("eigen") basis of each weight matrix.

Reference algorithm: https://github.com/nikhilvyas/SOAP (MIT), Vyas et al., 2024.

How it works, per weight matrix W with shape (rows, cols):
  1. Split the rows into blocks of 64 (the last block is zero-padded).
  2. For each block keep a running average of G @ G.T, the gradient covariance
     between its rows (a 64 x 64 matrix, called `gg`).
  3. Every `precondition_frequency` steps, eigendecompose `gg`. Its eigenvectors
     `q` define a rotated basis in which the rows are decorrelated.
  4. Rotate the gradient into that basis, run an ordinary Adam update there,
     and rotate the update back.

Compared with the reference implementation, covariances are only kept on the row
axis and in 64-row blocks. That keeps memory small (no vocabulary x vocabulary
matrices) while still preconditioning every matrix. Vectors (biases, norms) use
plain Adam. All state is FP32.

The state keys ('step', 'shape', 'm', 'v', 'gg', 'q') must not be renamed: saved
checkpoints (trainer.pt) store them.
"""
import math

import torch


class BlockSOAP(torch.optim.Optimizer):
    def __init__(self, params, lr=5e-6, betas=(0.9, 0.95), eps=1e-8,
                 weight_decay=0.01, block_size=64, precondition_frequency=20):
        if lr <= 0 or block_size < 1 or precondition_frequency < 1:
            raise ValueError('Invalid SOAP configuration')
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                        block_size=block_size, precondition_frequency=precondition_frequency)
        super().__init__(params, defaults)

    @staticmethod
    def _is_matrix(p):
        """True for parameters with at least two rows and two columns."""
        if p.ndim < 2:
            return False
        cols = p.shape[-1]
        rows = p.numel() // cols
        return cols > 1 and rows > 1

    def _init_state(self, p, state, block_size):
        state['step'] = 0
        if not self._is_matrix(p):
            state['m'] = torch.zeros_like(p)  # first moment
            state['v'] = torch.zeros_like(p)  # second moment
            return
        cols = p.shape[-1]
        rows = p.numel() // cols
        block = min(block_size, rows)
        count = math.ceil(rows / block)
        state['shape'] = (rows, cols, block, count)
        state['m'] = torch.zeros((count, block, cols), device=p.device)
        state['v'] = torch.zeros_like(state['m'])
        state['gg'] = torch.zeros((count, block, block), device=p.device)  # row covariance
        state['q'] = torch.eye(block, device=p.device).expand(count, -1, -1).clone()  # eigenbasis

    @staticmethod
    def _refresh_basis(state):
        """Recompute the eigenbasis and carry the Adam moments over into it."""
        block = state['gg'].shape[-1]
        device = state['gg'].device
        # Symmetrize, and add a tiny diagonal jitter so rank-deficient blocks stay solvable.
        gg = (state['gg'] + state['gg'].transpose(1, 2)) * 0.5
        jitter = gg.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12) * 1e-6
        eye = torch.eye(block, device=device)
        _, q = torch.linalg.eigh(gg + jitter[:, None, None] * eye)
        q = q.flip(-1).contiguous()  # largest eigenvalue first
        # rotation maps coordinates in the old basis to coordinates in the new one.
        rotation = torch.bmm(q.transpose(1, 2), state['q'])
        state['m'].copy_(torch.bmm(rotation, state['m']))
        # The second moment is diagonal, so transport it with squared rotation weights.
        state['v'].copy_(torch.bmm(rotation.square(), state['v']).clamp_min_(0))
        state['q'].copy_(q)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group['betas']
            for p in group['params']:
                if p.grad is None:
                    continue
                if p.dtype != torch.float32:
                    raise ValueError('SOAP requires FP32 master parameters')
                if p.grad.is_sparse:
                    raise ValueError('Sparse gradients unsupported')

                state = self.state[p]
                if not state:
                    self._init_state(p, state, group['block_size'])
                state['step'] += 1
                step = state['step']
                is_matrix = self._is_matrix(p)

                grad = p.grad.detach()
                if is_matrix:
                    rows, cols, block, count = state['shape']
                    # (rows, cols) -> zero-pad rows -> (count, block, cols)
                    padded = torch.nn.functional.pad(grad.reshape(rows, cols), (0, 0, 0, count * block - rows))
                    grad = padded.view(count, block, cols)
                    state['gg'].lerp_(torch.bmm(grad, grad.transpose(1, 2)) / cols, 1 - beta2)
                    if step == 1 or step % group['precondition_frequency'] == 0:
                        self._refresh_basis(state)
                    grad = torch.bmm(state['q'].transpose(1, 2), grad)  # into the eigenbasis

                # Plain Adam with bias correction (in the eigenbasis for matrices).
                state['m'].lerp_(grad, 1 - beta1)
                state['v'].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                m_hat = state['m'] / (1 - beta1 ** step)
                v_hat = state['v'] / (1 - beta2 ** step)
                update = m_hat / v_hat.sqrt().add_(group['eps'])

                if is_matrix:
                    # Back to the original basis, drop padding rows, restore the parameter shape.
                    update = torch.bmm(state['q'], update).reshape(count * block, cols)[:rows].reshape_as(p)

                p.mul_(1 - group['lr'] * group['weight_decay'])  # decoupled weight decay
                p.add_(update, alpha=-group['lr'])
        return loss
