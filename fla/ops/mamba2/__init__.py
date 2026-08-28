# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Mamba-2 SSD kernels vendored from `mamba_ssm` (state-spaces/mamba v2.2.6.post3)
# so that fla does not require `mamba_ssm` at runtime.
#
# NOTE: `mamba_split_conv1d_scan_combined` fuses the depthwise conv into the scan
# via the `causal_conv1d` CUDA package, so unlike the other two kernels it is not
# pure Triton and is only usable when that optional package is installed
# (`pip install flash-linear-attention[conv1d]`). Check
# `is_split_conv1d_scan_available` before calling it.

from .selective_state_update import selective_state_update
from .ssd_combined import (
    causal_conv1d_bwd_function,
    causal_conv1d_fwd_function,
    mamba_chunk_scan_combined,
    mamba_split_conv1d_scan_combined,
)

is_split_conv1d_scan_available = (
    causal_conv1d_fwd_function is not None and causal_conv1d_bwd_function is not None
)

__all__ = [
    'is_split_conv1d_scan_available',
    'mamba_chunk_scan_combined',
    'mamba_split_conv1d_scan_combined',
    'selective_state_update',
]
