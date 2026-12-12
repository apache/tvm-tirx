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

"""OpenCL cooperative matrix source checks, without a device runtime."""

import re
import shutil
import subprocess

import pytest
import tvm_ffi

import tvm_tirx
from tvm_tirx.script import tirx as T


def _build(func, **attrs):
    config = {
        "kind": "opencl",
        "supports_qcom_cooperative_matrix": True,
        **attrs,
    }
    target = tvm_tirx.target.Target(
        {key: value for key, value in config.items() if value is not None}
    )
    return tvm_ffi.get_global_func("target.build.opencl")(
        tvm_tirx.IRModule({"coopmat": func.with_attr("global_symbol", "coopmat")}), target
    ).inspect_source()


def _multiply(
    dtype="float16",
    out_dtype="float32",
    layout="row_major",
    index=0,
    zero_dtype=None,
    stride=None,
):
    m, n, k = 16, 16, 32 if dtype in ("int8", "uint8") else 16
    shape = f"{m}, {n}, {k}"
    zero = tvm_tirx.tirx.const(0, zero_dtype or out_dtype)
    stride = k if stride is None else stride

    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 64)
        data = T.alloc_tensor(ty_args=[T.Tensor((max(m, n) * k,), dtype, scope="shared")])
        output = T.alloc_tensor(ty_args=[T.Tensor((m * n,), out_dtype, scope="shared")])
        a = T.alloc_tensor(
            ty_args=[T.Tensor((m * k,), dtype, scope="wmma.matrix_a")],
            annotations={"fragment_shape": shape},
        )
        b = T.alloc_tensor(
            ty_args=[T.Tensor((n * k,), dtype, scope="wmma.matrix_b")],
            annotations={"fragment_shape": shape},
        )
        c = T.alloc_tensor(
            ty_args=[T.Tensor((m * n,), out_dtype, scope="wmma.accumulator")],
            annotations={"fragment_shape": shape},
        )
        T.gpu_load_matrix_sync(a.data, m, n, k, index, data.ptr_to([0]), stride, layout)
        T.gpu_load_matrix_sync(b.data, m, n, k, 0, data.ptr_to([0]), n, layout)
        T.gpu_fill_fragment(c.data, m, n, k, 0, zero)
        T.gpu_mma_sync(c.data, 0, a.data, 0, b.data, 0, c.data, 0)
        T.gpu_store_matrix_sync(c.data, m, n, k, 0, output.ptr_to([0]), n, layout)

    return main


@pytest.mark.parametrize("layout", ["row_major", "col_major"])
@pytest.mark.parametrize(
    "dtype,out_dtype,mask",
    [
        ("float16", "float16", 0),
        ("float16", "float32", 0),
        ("float32", "float32", 0),
        ("int8", "int32", 240),
        ("int8", "uint32", 48),
        ("uint8", "int32", 192),
        ("uint8", "uint32", 0),
    ],
)
def test_qcom_matrix(dtype, out_dtype, mask, layout):
    source = _build(_multiply(dtype, out_dtype, layout))
    assert "cl_qcom_kernel_cooperative_matrix" in source
    for use in ("A", "B", "ACCUMULATOR"):
        assert f"CLK_COOPERATIVE_MATRIX_{use}_QCOM" in source
    for op in ("init", "load", "store", "mulAdd"):
        assert f"qcom_coop_mat_{op}(" in source
    order = "ROW" if layout == "row_major" else "COLUMN"
    assert f"CLK_COOPERATIVE_MATRIX_LAYOUT_{order}_MAJOR_QCOM" in source
    operand = re.search(r"qcom_coop_mat_mulAdd\([^;]+,\s*(0x[\da-fA-F]+|\d+)[uU]?\s*\)", source)
    assert operand is not None
    assert int(operand.group(1), 0) == mask


def _conversion(dtype="float16", lanes=4, scope="wmma.matrix_a", extent=None, array_dtype=None):
    m, n, k = 8, 16, 32 if dtype in ("int8", "uint8") else (16 if dtype == "float16" else 8)
    rows, cols = (
        (k, n) if scope == "wmma.matrix_b" else (m, n if scope.endswith("accumulator") else k)
    )
    length = rows if scope == "wmma.matrix_b" else cols
    extent = length // lanes if extent is None else extent
    array_dtype = array_dtype or dtype
    array_dtype = array_dtype if lanes == 1 else f"{array_dtype}x{lanes}"

    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 64)
        fragment = T.alloc_tensor(
            ty_args=[T.Tensor((rows * cols,), dtype, scope=scope)],
            annotations={"fragment_shape": f"{m}, {n}, {k}"},
        )
        values = T.alloc_tensor(ty_args=[T.Tensor((extent,), array_dtype, scope="local")])
        T.gpu_construct_coopmat_qcom(fragment.data, m, n, k, values.data)
        T.gpu_deconstruct_coopmat_qcom(fragment.data, m, n, k, values.data)

    return main


@pytest.mark.parametrize(
    "dtype,scope,lanes",
    [
        ("float16", "wmma.matrix_a", 1),
        ("float16", "wmma.matrix_b", 4),
        ("float16", "wmma.accumulator", 8),
        ("float32", "wmma.matrix_a", 2),
        ("float32", "wmma.matrix_b", 1),
        ("float32", "wmma.accumulator", 16),
        ("int8", "wmma.matrix_a", 1),
        ("int8", "wmma.matrix_b", 4),
        ("uint8", "wmma.matrix_a", 2),
        ("uint8", "wmma.matrix_b", 1),
        ("int32", "wmma.accumulator", 4),
        ("uint32", "wmma.accumulator", 1),
    ],
)
def test_qcom_conversion(dtype, lanes, scope):
    source = _build(_conversion(dtype, lanes, scope))
    assert "cl_qcom_kernel_cooperative_matrix_conversion" in source
    assert "qcom_coop_mat_init(" in source
    assert "qcom_coop_mat_extract_array(" in source


@pytest.mark.parametrize("enabled", [None, False])
def test_matrix_requires_enabled_capability(enabled):
    with pytest.raises(ValueError):
        _build(_multiply(), supports_qcom_cooperative_matrix=enabled)


def test_conversion_requires_enabled_capability():
    with pytest.raises(ValueError):
        _build(_conversion(), supports_qcom_cooperative_matrix=False)


@pytest.mark.parametrize(
    "args",
    [
        {"index": 1},
        {"layout": "invalid"},
        {"dtype": "float32", "out_dtype": "float16"},
    ],
)
def test_matrix_rejects_invalid_contract(args):
    with pytest.raises(ValueError):
        _build(_multiply(**args))


def test_conversion_rejects_short_array():
    with pytest.raises(ValueError):
        _build(_conversion(extent=1))


@pytest.mark.parametrize(
    "dtype,scope",
    [
        ("int8", "wmma.accumulator"),
        ("int32", "wmma.matrix_a"),
    ],
)
def test_conversion_rejects_invalid_integer_fragment_profile(dtype, scope):
    with pytest.raises(ValueError):
        _build(_conversion(dtype, scope=scope))


@pytest.mark.parametrize(
    "dtype,array_dtype,scope",
    [
        ("int8", "uint8", "wmma.matrix_a"),
        ("int32", "uint32", "wmma.accumulator"),
    ],
)
def test_conversion_rejects_mismatched_integer_component_types(dtype, array_dtype, scope):
    with pytest.raises(ValueError):
        _build(_conversion(dtype, scope=scope, array_dtype=array_dtype))


@pytest.mark.parametrize("dtype", ["int8", "uint8"])
@pytest.mark.parametrize("lanes", [2, 3, 4, 8, 16])
def test_strided_byte_vectors_preserve_vector_type(dtype, lanes):
    @T.function
    def main(A_data: T.Ptr(dtype), C_data: T.Ptr(dtype)):
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        A = T.decl_tensor(A_data, ty_args=[T.Tensor((64,), dtype)])
        C = T.decl_tensor(C_data, ty_args=[T.Tensor((64,), dtype)])
        C[T.Ramp(0, 1, lanes)] = A[T.Ramp(0, 2, lanes)]

    source = _build(main)
    vector_type = f"{'char' if dtype == 'int8' else 'uchar'}{lanes}"
    assert vector_type in source
    assert "cl_qcom_kernel_cooperative_matrix" not in source
    assert "qcom_reqd_sub_group_size" not in source
    clang = shutil.which("clang")
    if clang:
        result = subprocess.run(
            [clang, "-x", "cl", "-cl-std=CL1.2", "-fsyntax-only", "-"],
            input=source,
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, result.stderr


def test_cooperative_kernel_requires_full_subgroup():
    source = _build(_multiply())
    assert 'qcom_reqd_sub_group_size("full")' in source
    assert "cl_qcom_reqd_sub_group_size" in source


def test_ordinary_kernel_in_mixed_module_has_no_cooperative_attributes():
    @T.function
    def ordinary():
        T.func_attr({"calling_conv": 2, "global_symbol": "ordinary"})
        T.evaluate(0)

    matrix = _multiply().with_attr("global_symbol", "matrix")
    module = tvm_tirx.IRModule({"ordinary": ordinary, "matrix": matrix})
    target = tvm_tirx.target.Target({"kind": "opencl", "supports_qcom_cooperative_matrix": True})
    source = tvm_ffi.get_global_func("target.build.opencl")(module, target).inspect_source()
    sections = re.split(r"// Function: ", source)
    ordinary_source = next(section for section in sections if section.startswith("ordinary\n"))
    assert "qcom_reqd_sub_group_size" not in ordinary_source
    assert "cl_qcom_kernel_cooperative_matrix" not in ordinary_source


def test_fp16_fill_converts_fp32_initializer():
    source = _build(_multiply(out_dtype="float16", zero_dtype="float32"))
    assert "qcom_coop_mat_init(" in source


@pytest.mark.parametrize(
    "dtype,value,valid",
    [
        ("int8", -128, True),
        ("int8", -129, False),
        ("uint8", 255, True),
        ("uint8", 256, False),
        ("int32", 2147483647, True),
        ("int32", 2147483648, False),
        ("uint32", 0, True),
        ("uint32", -1, False),
    ],
)
def test_integer_fragment_fill_component_bounds(dtype, value, valid):
    initializer = tvm_tirx.tirx.const(value, "int64")
    scope = "wmma.matrix_a" if dtype in ("int8", "uint8") else "wmma.accumulator"
    extent = 128 if scope == "wmma.matrix_a" else 256

    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 64)
        fragment = T.alloc_tensor(
            ty_args=[T.Tensor((extent,), dtype, scope=scope)],
            annotations={"fragment_shape": "16, 16, 8"},
        )
        T.gpu_fill_fragment(fragment.data, 16, 16, 8, 0, initializer)

    if valid:
        assert "qcom_coop_mat_init(" in _build(main)
    else:
        with pytest.raises(ValueError):
            _build(main)


@pytest.mark.parametrize("stride", [-1, 1 << 31])
def test_stride_outside_driver_abi_rejected(stride):
    with pytest.raises(ValueError):
        _build(_multiply(stride=stride))


if __name__ == "__main__":
    pytest.main([__file__])
