# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""CUDA regression tests for casting float8_e8m0fnu to wider floating-point types."""

import numpy as np
import pytest

import tvm_tirx
import tvm_tirx.testing
from tvm_tirx.script import tirx as T
from tvm_tirx.testing import env

NUM_CODES = 256
# Code 0xFF is NaN in E8M0; its decoding is tracked separately.
NUM_CHECKED_CODES = 255
UINT_OF = {"float32": "uint32", "bfloat16": "uint16", "float64": "uint64", "float16": "uint16"}


def make_e8m0_cast(dst_dtype, lanes):
    vec_dtype = dst_dtype if lanes == 1 else f"{dst_dtype}x{lanes}"

    @T.function
    def cast(A: T.Tensor((NUM_CODES,), "float8_e8m0fnu"), B: T.Tensor((NUM_CODES,), dst_dtype)):
        T.func_attr({"tirx.noalias": True})
        with T.launch_thread("threadIdx.x", NUM_CODES // lanes) as tx:
            i = tx if T.constexpr(lanes == 1) else T.ramp(tx * lanes, 1, lanes)
            B[i] = T.Cast(vec_dtype, A[i])

    return cast


@pytest.mark.gpu
@pytest.mark.skipif(not env.has_cuda(), reason="need cuda")
@pytest.mark.parametrize("lanes", [1, 2, 4])
@pytest.mark.parametrize("dst_dtype", ["float32", "bfloat16", "float64", "float16"])
def test_e8m0_cast_all_codes(dst_dtype, lanes):
    if dst_dtype == "float64" and lanes != 1:
        pytest.skip(
            "vector float8_e8m0fnu -> float64 is not supported by CUDA codegen on targets "
            "with native fp8"
        )
    ml_dtypes = pytest.importorskip("ml_dtypes")
    dev = tvm_tirx.cuda(0)
    source = np.arange(NUM_CODES, dtype="uint8").view(ml_dtypes.float8_e8m0fnu)
    np_dst = ml_dtypes.bfloat16 if dst_dtype == "bfloat16" else np.dtype(dst_dtype)

    func = tvm_tirx.compile(make_e8m0_cast(dst_dtype, lanes), target="cuda")
    a = tvm_tirx.runtime.tensor(source, device=dev)
    b = tvm_tirx.runtime.tensor(np.zeros(NUM_CODES, dtype=np_dst), device=dev)
    func(a, b)

    uint = UINT_OF[dst_dtype]
    with np.errstate(over="ignore"):
        expected = source.astype(np_dst)
    np.testing.assert_array_equal(
        b.numpy().view(uint)[:NUM_CHECKED_CODES],
        expected.view(uint)[:NUM_CHECKED_CODES],
    )
