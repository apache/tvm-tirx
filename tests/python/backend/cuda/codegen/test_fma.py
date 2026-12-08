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
"""CUDA source generation for prim.fma."""

import re

import pytest

import tvm_tirx
from tvm_tirx.script import tirx as T

TARGET = {"kind": "cuda", "arch": "sm_100a"}


def cuda_source(function):
    target = tvm_tirx.target.Target(TARGET)
    mod = tvm_tirx.IRModule.from_expr(function.with_attr("target", target))
    return tvm_tirx.compile(mod, target=target).mod.imports[0].inspect_source()


@pytest.mark.parametrize(
    ("dtype", "intrinsic"),
    [("float32", "fmaf"), ("float64", "fma"), ("float16", "__hfma"), ("bfloat16", "__hfma")],
)
def test_fma_source(dtype, intrinsic):
    @T.function
    def kernel(A: T.Tensor((32,), dtype), B: T.Tensor((32,), dtype), C: T.Tensor((32,), dtype)):
        T.func_attr({"global_symbol": "fma_kernel", "tirx.noalias": True})
        with T.launch_thread("threadIdx.x", 32) as i:
            C[i] = T.fma(A[i], B[i], C[i])

    source = cuda_source(kernel)
    assert re.search(rf"(?<![\w]){re.escape(intrinsic)}\(", source), source


def test_mul_add_is_not_forced_into_fma():
    @T.function
    def kernel(
        A: T.Tensor((32,), "float32"),
        B: T.Tensor((32,), "float32"),
        C: T.Tensor((32,), "float32"),
    ):
        T.func_attr({"global_symbol": "mul_add_kernel", "tirx.noalias": True})
        with T.launch_thread("threadIdx.x", 32) as i:
            C[i] = A[i] * B[i] + C[i]

    assert not re.search(r"\bfmaf\(", cuda_source(kernel))
