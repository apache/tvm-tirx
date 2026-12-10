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
        "thread_warp_size": 64,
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
    m=16,
    n=16,
    k=None,
    threads=64,
    zero_dtype=None,
    fill_value=0,
    stride=None,
):
    k = k if k is not None else (32 if dtype in ("int8", "uint8") else 16)
    shape = f"{m}, {n}, {k}"
    zero = tvm_tirx.tirx.const(fill_value, zero_dtype or out_dtype)
    stride = k if stride is None else stride

    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", threads)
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
    assert "#pragma OPENCL EXTENSION cl_qcom_kernel_cooperative_matrix : enable" in source
    assert "#ifdef cl_qcom_kernel_cooperative_matrix\n" in source
    assert (
        "#pragma OPENCL EXTENSION cl_qcom_kernel_cooperative_matrix_conversion : enable" in source
    )
    assert "#ifdef cl_qcom_kernel_cooperative_matrix_conversion\n" in source
    assert source.count("__attribute__((qcom_coop_mat(") == 3
    for use in ("A", "B", "ACCUMULATOR"):
        assert f"CLK_COOPERATIVE_MATRIX_{use}_QCOM" in source
    assert 'qcom_coop_mat("CLK_' not in source
    for op in ("init", "load", "store", "mulAdd"):
        assert f"qcom_coop_mat_{op}(" in source
    order = "ROW" if layout == "row_major" else "COLUMN"
    assert f"CLK_COOPERATIVE_MATRIX_LAYOUT_{order}_MAJOR_QCOM, (int)(" in source
    assert re.search(rf"qcom_coop_mat_mulAdd\([^;]+, {mask}u\)", source)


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
    "dtype,scope",
    [
        ("float16", "wmma.matrix_a"),
        ("float16", "wmma.matrix_b"),
        ("float16", "wmma.accumulator"),
        ("float32", "wmma.matrix_a"),
        ("float32", "wmma.matrix_b"),
        ("float32", "wmma.accumulator"),
        ("int8", "wmma.matrix_a"),
        ("int8", "wmma.matrix_b"),
        ("uint8", "wmma.matrix_a"),
        ("uint8", "wmma.matrix_b"),
        ("int32", "wmma.accumulator"),
        ("uint32", "wmma.accumulator"),
    ],
)
@pytest.mark.parametrize("lanes", [1, 2, 4])
def test_qcom_conversion(dtype, lanes, scope):
    type_name = {
        "float16": "half",
        "float32": "float",
        "int8": "char",
        "uint8": "uchar",
        "int32": "int",
        "uint32": "uint",
    }[dtype]
    source = _build(_conversion(dtype, lanes, scope), thread_warp_size=64)
    assert "cl_qcom_kernel_cooperative_matrix_conversion : enable" in source
    assert "qcom_coop_mat_init(" in source
    assert "qcom_coop_mat_extract_array(" in source
    assert f"({type_name}*)" in source


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("lanes", [8, 16])
def test_wide_vector_accumulator_conversion(dtype, lanes):
    source = _build(_conversion(dtype, lanes, "wmma.accumulator"))
    assert "qcom_coop_mat_init(" in source
    assert "qcom_coop_mat_extract_array(" in source


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize(
    "operation", ["tirx.gpu_construct_coopmat_qcom", "tirx.gpu_deconstruct_coopmat_qcom"]
)
def test_conversion_rejects_padded_three_lane_vectors(dtype, operation):
    k = 16 if dtype == "float16" else 8
    array_dtype = f"{dtype}x3"

    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 64)
        fragment = T.alloc_tensor(
            ty_args=[T.Tensor((8 * 48,), dtype, scope="wmma.accumulator")],
            annotations={"fragment_shape": f"8, 48, {k}"},
        )
        values = T.alloc_tensor(ty_args=[T.Tensor((16,), array_dtype, scope="local")])
        T.evaluate(T.call_intrin(operation, fragment.data, 8, 48, k, values.data, ty=None))

    with pytest.raises(ValueError, match="padded three-lane vectors"):
        _build(main)


@pytest.mark.parametrize("enabled", [None, False])
def test_matrix_codegen_is_enabled_by_fragment_use(enabled):
    source = _build(_multiply(), supports_qcom_cooperative_matrix=enabled)
    assert "qcom_coop_mat_mulAdd(" in source
    assert "cl_qcom_kernel_cooperative_matrix" in source


def test_conversion_codegen_is_enabled_by_fragment_use():
    source = _build(_conversion(), supports_qcom_cooperative_matrix=False)
    assert "qcom_coop_mat_init(" in source
    assert "cl_qcom_kernel_cooperative_matrix_conversion" in source


@pytest.mark.parametrize(
    "args,message",
    [
        ({"index": 1}, "index zero"),
        ({"layout": "invalid"}, "layout must be"),
        ({"dtype": "float32", "out_dtype": "float16"}, "multiply type profile"),
    ],
)
def test_matrix_rejects_invalid_contract(args, message):
    with pytest.raises(ValueError, match=message):
        _build(_multiply(**args))


def test_conversion_rejects_short_array():
    with pytest.raises(ValueError, match="array is too small"):
        _build(
            _conversion(extent=1),
            thread_warp_size=64,
        )


@pytest.mark.parametrize(
    "dtype,scope",
    [
        ("int8", "wmma.accumulator"),
        ("uint8", "wmma.accumulator"),
        ("int32", "wmma.matrix_a"),
        ("uint32", "wmma.matrix_b"),
    ],
)
def test_conversion_rejects_invalid_integer_fragment_profile(dtype, scope):
    with pytest.raises(ValueError, match="8-bit inputs and 32-bit accumulators"):
        _build(
            _conversion(dtype, scope=scope),
            thread_warp_size=64,
        )


@pytest.mark.parametrize(
    "dtype,array_dtype,scope",
    [
        ("int8", "uint8", "wmma.matrix_a"),
        ("uint8", "int8", "wmma.matrix_b"),
        ("int32", "uint32", "wmma.accumulator"),
        ("uint32", "int32", "wmma.accumulator"),
    ],
)
def test_conversion_rejects_mismatched_integer_component_types(dtype, array_dtype, scope):
    with pytest.raises(ValueError, match=r"matching.*array and fragment types"):
        _build(
            _conversion(dtype, scope=scope, array_dtype=array_dtype),
            thread_warp_size=64,
        )


@pytest.mark.parametrize("dtype", ["int8", "uint8"])
@pytest.mark.parametrize("lanes", [2, 3, 4, 8, 16])
@pytest.mark.parametrize("matrix_capability", [False, True])
def test_strided_byte_vectors_preserve_byte_packing(dtype, lanes, matrix_capability):
    @T.function
    def main(A_data: T.Ptr(dtype), C_data: T.Ptr(dtype)):
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        A = T.decl_tensor(A_data, ty_args=[T.Tensor((64,), dtype)])
        C = T.decl_tensor(C_data, ty_args=[T.Tensor((64,), dtype)])
        C[T.Ramp(0, 1, lanes)] = A[T.Ramp(0, 2, lanes)]

    source = _build(main, supports_qcom_cooperative_matrix=matrix_capability)
    vector_type = f"{'char' if dtype == 'int8' else 'uchar'}{lanes}"
    if lanes in (2, 4):
        assert f"as_{vector_type}(({'ushort' if lanes == 2 else 'uint'})(" in source
        assert "0x000000ffu" in source
        assert "& ((uint)(" in source
    else:
        assert f"(({vector_type})(" in source
        assert "0x000000ff" not in source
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
    assert '__attribute__((qcom_reqd_sub_group_size("full")))' in source
    assert "#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable" in source


def test_ordinary_kernel_in_mixed_module_has_no_cooperative_attributes():
    @T.function
    def ordinary():
        T.func_attr({"calling_conv": 2, "global_symbol": "ordinary"})
        T.evaluate(0)

    matrix = _multiply().with_attr("global_symbol", "matrix")
    module = tvm_tirx.IRModule({"ordinary": ordinary, "matrix": matrix})
    target = tvm_tirx.target.Target(
        {"kind": "opencl", "supports_qcom_cooperative_matrix": True, "thread_warp_size": 64}
    )
    source = tvm_ffi.get_global_func("target.build.opencl")(module, target).inspect_source()
    sections = re.split(r"// Function: ", source)
    ordinary_source = next(section for section in sections if section.startswith("ordinary\n"))
    assert "qcom_reqd_sub_group_size" not in ordinary_source
    assert "cl_qcom_kernel_cooperative_matrix" not in ordinary_source


def test_collective_before_lexical_thread_binding_uses_kernel_launch_extent():
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        c = T.alloc_tensor(
            ty_args=[T.Tensor((256,), "float32", scope="wmma.accumulator")],
            annotations={"fragment_shape": "16, 16, 8"},
        )
        T.gpu_fill_fragment(c.data, 16, 16, 8, 0, T.float32(0))
        with T.launch_thread("threadIdx.x", 64) as tx:
            values = T.alloc_tensor(ty_args=[T.Tensor((1,), "float32", scope="local")])
            values[0] = T.Cast("float32", tx)

    source = _build(main)
    assert source.index("qcom_coop_mat_init(") < source.index("get_local_id(0)")
    assert 'qcom_reqd_sub_group_size("full")' in source


@pytest.mark.parametrize("size", [1, 24, 32, 128])
def test_subgroup_size_does_not_gate_codegen(size):
    assert "qcom_coop_mat_mulAdd(" in _build(_multiply(), thread_warp_size=size)


@pytest.mark.parametrize("threads", [1, 32, 65])
def test_launch_size_does_not_gate_codegen(threads):
    assert "qcom_coop_mat_mulAdd(" in _build(_multiply(threads=threads))


def test_lane_divergent_collective_codegen():
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        tx = T.launch_thread("threadIdx.x", 64)
        c = T.alloc_tensor(
            ty_args=[T.Tensor((256,), "float32", scope="wmma.accumulator")],
            annotations={"fragment_shape": "16, 16, 8"},
        )
        if tx < 32:
            T.gpu_fill_fragment(c.data, 16, 16, 8, 0, T.float32(0))

    assert "qcom_coop_mat_init(" in _build(main)


@pytest.mark.parametrize("exit_kind", ["return", "break", "continue"])
def test_lane_divergent_exit_codegen(exit_kind):
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        tx = T.launch_thread("threadIdx.x", 64)
        c = T.alloc_tensor(
            ty_args=[T.Tensor((256,), "float32", scope="wmma.accumulator")],
            annotations={"fragment_shape": "16, 16, 8"},
        )
        T.gpu_fill_fragment(c.data, 16, 16, 8, 0, T.float32(0))
        for _ in T.serial(2):
            if tx < 32:
                if T.constexpr(exit_kind == "return"):
                    return T.int32(0)
                elif T.constexpr(exit_kind == "break"):
                    break
                else:
                    continue

    assert "qcom_coop_mat_init(" in _build(main)


def test_fp16_fill_converts_fp32_initializer():
    source = _build(_multiply(out_dtype="float16", zero_dtype="float32"))
    assert re.search(r"qcom_coop_mat_init\(\(convert_half\(", source)


@pytest.mark.parametrize("dtype,value", [("int32", 1 << 31), ("uint32", -1)])
def test_integer_fill_rejects_out_of_range_initializer(dtype, value):
    with pytest.raises(ValueError, match=r"initializer.*range"):
        _build(_multiply("int8", dtype, zero_dtype="int64", fill_value=value))


@pytest.mark.parametrize(
    "dtype,minimum,maximum",
    [
        ("int8", -128, 127),
        ("uint8", 0, 255),
        ("int32", -2147483648, 2147483647),
        ("uint32", 0, 4294967295),
    ],
)
@pytest.mark.parametrize("boundary", ["minimum", "maximum", "below", "above"])
def test_integer_fragment_fill_component_bounds(dtype, minimum, maximum, boundary):
    values = {"minimum": minimum, "maximum": maximum, "below": minimum - 1, "above": maximum + 1}
    initializer = tvm_tirx.tirx.const(values[boundary], "int64")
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

    if boundary in ("below", "above"):
        with pytest.raises(ValueError, match=r"initializer.*range"):
            _build(main)
    else:
        assert "qcom_coop_mat_init(" in _build(main)


def test_lane_varying_initializer_codegen():
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        tx = T.launch_thread("threadIdx.x", 64)
        c = T.alloc_tensor(
            ty_args=[T.Tensor((256,), "float32", scope="wmma.accumulator")],
            annotations={"fragment_shape": "16, 16, 8"},
        )
        T.gpu_fill_fragment(c.data, 16, 16, 8, 0, T.Cast("float32", tx))

    assert "qcom_coop_mat_init(" in _build(main)


@pytest.mark.parametrize("name", ["get_sub_group_local_id", "unknown_uniform_looking_call"])
def test_unknown_call_initializer_codegen(name):
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 64)
        c = T.alloc_tensor(
            ty_args=[T.Tensor((256,), "float32", scope="wmma.accumulator")],
            annotations={"fragment_shape": "16, 16, 8"},
        )
        lane = T.call_pure_extern(name, ty=T.uint32)
        T.gpu_fill_fragment(c.data, 16, 16, 8, 0, T.Cast("float32", lane))

    assert "qcom_coop_mat_init(" in _build(main)


def test_unknown_call_condition_codegen():
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        _tx = T.launch_thread("threadIdx.x", 64)
        c = T.alloc_tensor(
            ty_args=[T.Tensor((256,), "float32", scope="wmma.accumulator")],
            annotations={"fragment_shape": "16, 16, 8"},
        )
        lane = T.call_pure_extern("get_sub_group_local_id", ty=T.uint32)
        if lane == 0:
            T.gpu_fill_fragment(c.data, 16, 16, 8, 0, T.float32(0))

    assert "qcom_coop_mat_init(" in _build(main)


@pytest.mark.parametrize("stride", [-1, 1 << 31])
def test_stride_outside_driver_abi_rejected(stride):
    with pytest.raises(ValueError, match="positive 32-bit constant"):
        _build(_multiply(stride=stride))


def test_lane_varying_matrix_pointer_codegen():
    @T.function
    def main():
        T.func_attr({"calling_conv": 2, "global_symbol": "main", "tirx.noalias": True})
        tx = T.launch_thread("threadIdx.x", 64)
        data = T.alloc_tensor(ty_args=[T.Tensor((256,), "float32", scope="shared")])
        a = T.alloc_tensor(
            ty_args=[T.Tensor((128,), "float32", scope="wmma.matrix_a")],
            annotations={"fragment_shape": "16, 16, 8"},
        )
        T.gpu_load_matrix_sync(a.data, 16, 16, 8, 0, data.ptr_to([tx]), 8, "row_major")

    assert "qcom_coop_mat_load(" in _build(main)


if __name__ == "__main__":
    pytest.main([__file__])
