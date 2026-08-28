# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Regression tests for the vendored Mamba2 SSD kernels and the layer that drives them.

These cover the group-to-head mapping (wrong for `n_groups > 1`), the conv cache
handoff between prefill and decoding (silently stale from the second decoded token),
and the fused conv+scan path (only reachable with `causal_conv1d` installed).
"""

import pytest
import torch

from fla.layers.mamba2 import Mamba2
from fla.ops.mamba2 import is_split_conv1d_scan_available, mamba_chunk_scan_combined
from fla.utils import assert_close, device


def naive_ssd(x, dt, A, B, C, D):
    """Sequential SSD reference. Head `h` reads group `h // (num_heads // n_groups)`
    as a plain integer index, so the group mapping is stated rather than inherited
    from a `repeat`/`repeat_interleave` expansion.
    """
    N_B, T, H, P = x.shape
    G, N = B.shape[2], B.shape[3]
    per = H // G
    y = torch.zeros_like(x)
    state = x.new_zeros(N_B, H, P, N)
    for t in range(T):
        for h in range(H):
            g = h // per
            dA = torch.exp(dt[:, t, h] * A[h])
            state[:, h] = (
                dA[:, None, None] * state[:, h]
                + (dt[:, t, h][:, None] * x[:, t, h])[:, :, None] * B[:, t, g][:, None, :]
            )
            y[:, t, h] = (state[:, h] * C[:, t, g][:, None, :]).sum(-1) + D[h] * x[:, t, h]
    return y, state


def make_layer(n_groups, dtype=torch.float32, **kwargs):
    return Mamba2(
        hidden_size=128,
        state_size=32,
        head_dim=32,
        n_groups=n_groups,
        chunk_size=64,
        layer_idx=0,
        **kwargs,
    ).to(device=device, dtype=dtype).eval()


@pytest.mark.parametrize(
    ('H', 'G'),
    [
        pytest.param(*test, id="H{}-G{}".format(*test))
        for test in [(8, 1), (8, 2), (8, 4), (8, 8), (12, 3)]
    ],
)
def test_chunk_scan_group_mapping(H: int, G: int):
    """The chunked kernel must map head `h` to group `h // (H // G)`."""
    torch.manual_seed(42)
    N_B, T, P, N, chunk_size = 2, 32, 16, 8, 8
    x = 0.1 * torch.randn(N_B, T, H, P, device=device)
    dt = 0.5 * torch.rand(N_B, T, H, device=device)
    A = -torch.rand(H, device=device)
    B = 0.1 * torch.randn(N_B, T, G, N, device=device)
    C = 0.1 * torch.randn(N_B, T, G, N, device=device)
    D = torch.rand(H, device=device)

    ref_y, ref_state = naive_ssd(x, dt, A, B, C, D)
    tri_y, tri_state = mamba_chunk_scan_combined(
        x, dt, A, B, C, chunk_size, D=D, return_final_states=True,
    )
    assert_close('y', ref_y, tri_y, 0.005)
    assert_close('state', ref_state, tri_state, 0.005)


def test_chunk_scan_rejects_tiled_group_mapping():
    """Guard the guard: the reference must actually separate the two mappings.

    `repeat` gives head `h` group `h % G`; the correct mapping is `h // (H // G)`.
    They coincide only at `G in {1, H}`, which is why the bug hid under `n_groups=1`.
    """
    torch.manual_seed(42)
    N_B, T, H, G, P, N, chunk_size = 2, 32, 8, 2, 16, 8, 8
    x = 0.1 * torch.randn(N_B, T, H, P, device=device)
    dt = 0.5 * torch.rand(N_B, T, H, device=device)
    A = -torch.rand(H, device=device)
    B = 0.1 * torch.randn(N_B, T, G, N, device=device)
    C = 0.1 * torch.randn(N_B, T, G, N, device=device)
    D = torch.rand(H, device=device)

    ref_y, _ = naive_ssd(x, dt, A, B, C, D)
    per = H // G
    y_interleave = mamba_chunk_scan_combined(
        x, dt, A, B.repeat_interleave(per, dim=2), C.repeat_interleave(per, dim=2),
        chunk_size, D=D,
    )
    y_tiled = mamba_chunk_scan_combined(
        x, dt, A, B.repeat(1, 1, per, 1), C.repeat(1, 1, per, 1), chunk_size, D=D,
    )
    assert_close('interleaved', ref_y, y_interleave, 0.005)
    tiled_err = (ref_y - y_tiled).abs().max()
    assert tiled_err > 1e-3, f'reference cannot detect a wrong mapping (err {tiled_err})'


@pytest.mark.parametrize(
    ('n_groups', 'rmsnorm', 'D_has_hdim'),
    [
        pytest.param(*test, id="G{}-rmsnorm{}-D_has_hdim{}".format(*test))
        for test in [
            (1, True, False), (2, True, False), (4, True, False),
            (2, False, False), (2, True, True), (2, False, True),
        ]
    ],
)
def test_kernel_forward_matches_torch_forward(n_groups: int, rmsnorm: bool, D_has_hdim: bool):
    """The Triton path and the pure-torch reference must agree on prefill."""
    torch.manual_seed(42)
    layer = make_layer(n_groups, rmsnorm=rmsnorm, D_has_hdim=D_has_hdim)
    x = torch.randn(2, 96, 128, device=device)
    with torch.no_grad():
        tri_o, tri_conv, tri_ssm = layer.cuda_kernels_forward(x, None, True, None)
        ref_o, ref_conv, ref_ssm = layer.torch_forward(x, None, True, None)
    assert_close('o', ref_o, tri_o, 0.005)
    assert_close('conv_state', ref_conv, tri_conv, 0.005)
    assert_close('recurrent_state', ref_ssm, tri_ssm, 0.005)


@pytest.mark.parametrize('path', ['cuda_kernels_forward', 'torch_forward'])
@pytest.mark.parametrize('n_groups', [1, 2])
def test_stepwise_decode_matches_full_forward(path: str, n_groups: int):
    """Prefill then decode one token at a time must reproduce the full forward.

    Regression test for the conv cache being stored non-contiguously: the first
    decoded token was correct and every later one read a stale cache.
    """
    torch.manual_seed(42)
    layer = make_layer(n_groups)
    forward = getattr(layer, path)
    T, S = 96, 8
    x = torch.randn(2, T, 128, device=device)
    with torch.no_grad():
        full, _, _ = forward(x, None, False, None)
        _, conv_state, ssm_state = forward(x[:, :T - S], None, True, None)
        state = {'conv_state': conv_state, 'recurrent_state': ssm_state}
        outputs = []
        for i in range(T - S, T):
            o, conv_state, ssm_state = forward(x[:, i:i + 1], state, True, None)
            state = {'conv_state': conv_state, 'recurrent_state': ssm_state}
            outputs.append(o[:, 0])
    assert_close('o', full[:, T - S:], torch.stack(outputs, dim=1), 0.005)


@pytest.mark.skipif(
    not is_split_conv1d_scan_available,
    reason='`causal_conv1d` is required by the fused conv+scan kernel.',
)
@pytest.mark.parametrize('n_groups', [1, 2])
def test_fused_split_conv_scan_matches_unfused(n_groups: int):
    """The fused training kernel must agree with the unfused path on outputs and grads."""
    torch.manual_seed(42)
    layer = make_layer(n_groups, backend='cuda')
    x = torch.randn(2, 128, 128, device=device)

    def run(training):
        layer.train(training)
        xx = x.clone().requires_grad_()
        o, _, _ = layer.cuda_kernels_forward(xx, None, use_cache=False, attention_mask=None)
        o.sum().backward()
        grads = {n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None}
        layer.zero_grad(set_to_none=True)
        return o, xx.grad.clone(), grads

    fused_o, fused_dx, fused_grads = run(True)
    unfused_o, unfused_dx, unfused_grads = run(False)

    assert set(fused_grads) == set(unfused_grads)
    assert_close('o', unfused_o, fused_o, 0.005)
    assert_close('dx', unfused_dx, fused_dx, 0.005)
    for name in unfused_grads:
        assert_close(f'd{name}', unfused_grads[name], fused_grads[name], 0.005)
