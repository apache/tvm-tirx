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
"""Regression tests for casting float8_e8m0fnu to wider floating-point types."""

import numpy as np
import pytest

import tvm_tirx
import tvm_tirx.testing
from tvm_tirx.script import tirx as T

NUM_CODES = 256
# Code 0xFF is NaN in E8M0; its decoding is tracked separately, so only
# codes 0x00..0xFE are compared bit-exactly.
NUM_CHECKED_CODES = 255
UINT_OF = {"float32": "uint32", "bfloat16": "uint16", "float64": "uint64", "float16": "uint16"}


def make_e8m0_cast(dst_dtype, lanes):
    """Build a kernel that casts all 256 E8M0 codes to ``dst_dtype``."""
    if lanes == 1:

        @T.function
        def cast(A: T.Tensor((NUM_CODES,), "float8_e8m0fnu"), B: T.Tensor((NUM_CODES,), dst_dtype)):
            for i in range(NUM_CODES):
                B[i] = T.Cast(dst_dtype, A[i])

        return cast

    vec_dtype = f"{dst_dtype}x{lanes}"

    @T.function
    def cast_vec(A: T.Tensor((NUM_CODES,), "float8_e8m0fnu"), B: T.Tensor((NUM_CODES,), dst_dtype)):
        for i in range(NUM_CODES // lanes):
            B[T.ramp(i * lanes, 1, lanes)] = T.Cast(vec_dtype, A[T.ramp(i * lanes, 1, lanes)])

    return cast_vec


def run_e8m0_cast(dst_dtype, lanes, target, dev):
    ml_dtypes = pytest.importorskip("ml_dtypes")
    codes = np.arange(NUM_CODES, dtype="uint8")
    source = codes.view(ml_dtypes.float8_e8m0fnu)
    np_dst = ml_dtypes.bfloat16 if dst_dtype == "bfloat16" else np.dtype(dst_dtype)

    func = tvm_tirx.compile(make_e8m0_cast(dst_dtype, lanes), target=target)
    a = tvm_tirx.runtime.tensor(source, device=dev)
    b = tvm_tirx.runtime.tensor(np.zeros(NUM_CODES, dtype=np_dst), device=dev)
    func(a, b)

    uint = UINT_OF[dst_dtype]
    actual = b.numpy().view(uint)[:NUM_CHECKED_CODES]
    with np.errstate(over="ignore"):
        expected = source.astype(np_dst)
    expected = expected.view(uint)[:NUM_CHECKED_CODES]
    np.testing.assert_array_equal(actual, expected)
    return actual


@pytest.mark.parametrize("lanes", [1, 2, 4])
@pytest.mark.parametrize("dst_dtype", ["float32", "bfloat16", "float64", "float16"])
def test_e8m0_cast_all_codes(dst_dtype, lanes):
    if not tvm_tirx.testing.device_enabled("llvm"):
        pytest.skip("LLVM is not enabled")
    actual = run_e8m0_cast(dst_dtype, lanes, "llvm", tvm_tirx.cpu(0))
    # Code 0x00 encodes 2^-127, not zero.
    expected_code0 = {
        "float32": 0x00400000,
        "bfloat16": 0x0040,
        "float64": np.float64(2.0**-127).view("uint64"),
        "float16": 0x0000,  # 2^-127 underflows float16.
    }[dst_dtype]
    assert int(actual[0]) == int(expected_code0)


def test_bfloat16_to_float32_keeps_signed_zero():
    if not tvm_tirx.testing.device_enabled("llvm"):
        pytest.skip("LLVM is not enabled")
    ml_dtypes = pytest.importorskip("ml_dtypes")

    @T.function
    def cast(A: T.Tensor((4,), "bfloat16"), B: T.Tensor((4,), "float32")):
        for i in range(4):
            B[i] = T.Cast("float32", A[i])

    source = np.array([0x0000, 0x8000, 0x3F80, 0x0040], dtype="uint16").view(ml_dtypes.bfloat16)
    a = tvm_tirx.runtime.tensor(source)
    b = tvm_tirx.runtime.tensor(np.ones(4, dtype="float32"))
    tvm_tirx.compile(cast, target="llvm")(a, b)
    np.testing.assert_array_equal(
        b.numpy().view("uint32"),
        np.array([0x00000000, 0x80000000, 0x3F800000, 0x00400000], dtype="uint32"),
    )
