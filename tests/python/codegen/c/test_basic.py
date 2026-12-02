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

import shutil

import numpy as np
import pytest
import tvm_ffi

import tvm_tirx
import tvm_tirx.testing
from tvm_tirx.script import ir as I
from tvm_tirx.script import tirx as T
from tvm_tirx.support import utils


def test_add():
    nn = 1024

    @I.ir_module
    class Module:
        @T.function
        def test_fadd(
            A: T.Tensor((1024,), "float32"),
            B: T.Tensor((1024,), "float32"),
            C: T.Tensor((1024,), "float32"),
        ):
            T.func_attr({"tirx.noalias": True})
            for i0 in range(1024):
                C[i0] = A[i0] + B[i0]

    def check_c():
        mhost = tvm_tirx.compile(Module, target="c")
        temp = utils.tempdir()
        path_dso = temp.relpath("temp.so")
        mhost.export_library(path_dso)
        m = tvm_tirx.runtime.load_module(path_dso)
        fadd = m["test_fadd"]
        dev = tvm_tirx.cpu(0)
        n = nn
        a = tvm_tirx.runtime.tensor(np.random.uniform(size=n).astype("float32"), dev)
        b = tvm_tirx.runtime.tensor(np.random.uniform(size=n).astype("float32"), dev)
        c = tvm_tirx.runtime.tensor(np.zeros(n, dtype="float32"), dev)
        fadd(a, b, c)
        tvm_tirx.testing.assert_allclose(c.numpy(), a.numpy() + b.numpy())

    check_c()


def test_packed_initializer_names_across_functions():
    @I.ir_module
    class Module:
        @T.function
        def first(foo_packed_init: T.int32) -> T.int32:
            result: T.let[T.int32] = T.call_packed("foo", foo_packed_init, ty="int32")
            return result

        @T.function
        def second(foo_packed_init_1: T.int32) -> T.int32:
            result: T.let[T.int32] = T.call_packed("foo", foo_packed_init_1, ty="int32")
            return result

    @tvm_ffi.register_global_func("foo")
    def foo(x):
        return x + 1

    try:
        executable = tvm_tirx.compile(Module, target="c").jit()
        assert executable["first"](4) == 5
        assert executable["second"](8) == 9
    finally:
        tvm_ffi.registry.remove_global_func("foo")


def test_reinterpret():
    nn = 1024

    @I.ir_module
    class Module:
        @T.function
        def test_reinterpret(
            A: T.Tensor((1024,), "int32"),
            B: T.Tensor((1024,), "float32"),
        ):
            T.func_attr({"tirx.noalias": True})
            for i0 in range(1024):
                B[i0] = T.reinterpret(A[i0] + 2, ty="float32")

    def check_c():
        mhost = tvm_tirx.compile(Module, target="c")
        temp = utils.tempdir()
        path_dso = temp.relpath("temp.so")
        mhost.export_library(path_dso)
        m = tvm_tirx.runtime.load_module(path_dso)
        fadd = m["test_reinterpret"]
        dev = tvm_tirx.cpu(0)
        n = nn
        a = tvm_tirx.runtime.tensor(np.random.randint(-(2**30), 2**30, size=n).astype("int32"), dev)
        b = tvm_tirx.runtime.tensor(np.zeros(n, dtype="float32"), dev)
        fadd(a, b)
        tvm_tirx.testing.assert_allclose(b.numpy(), (2 + a.numpy()).view("float32"))

    check_c()


def test_ceil():
    nn = 1024

    @I.ir_module
    class Module:
        @T.function
        def test_ceil(
            A: T.Tensor((1024,), "float32"),
            B: T.Tensor((1024,), "float32"),
        ):
            T.func_attr({"tirx.noalias": True})
            for i0 in range(1024):
                B[i0] = T.ceil(A[i0])

    def check_c():
        mhost = tvm_tirx.compile(Module, target="c")
        temp = utils.tempdir()
        path_dso = temp.relpath("temp.so")
        mhost.export_library(path_dso)
        m = tvm_tirx.runtime.load_module(path_dso)
        fceil = m["test_ceil"]
        dev = tvm_tirx.cpu(0)
        n = nn
        a = tvm_tirx.runtime.tensor(np.random.rand(n).astype("float32"), dev)
        b = tvm_tirx.runtime.tensor(np.zeros(n, dtype="float32"), dev)
        fceil(a, b)
        tvm_tirx.testing.assert_allclose(b.numpy(), (np.ceil(a.numpy()).view("float32")))

    check_c()


def test_floor():
    nn = 1024

    @I.ir_module
    class Module:
        @T.function
        def test_floor(
            A: T.Tensor((1024,), "float32"),
            B: T.Tensor((1024,), "float32"),
        ):
            T.func_attr({"tirx.noalias": True})
            for i0 in range(1024):
                B[i0] = T.floor(A[i0])

    def check_c():
        mhost = tvm_tirx.compile(Module, target="c")
        temp = utils.tempdir()
        path_dso = temp.relpath("temp.so")
        mhost.export_library(path_dso)
        m = tvm_tirx.runtime.load_module(path_dso)
        ffloor = m["test_floor"]
        dev = tvm_tirx.cpu(0)
        n = nn
        a = tvm_tirx.runtime.tensor(np.random.rand(n).astype("float32"), dev)
        b = tvm_tirx.runtime.tensor(np.zeros(n, dtype="float32"), dev)
        ffloor(a, b)
        tvm_tirx.testing.assert_allclose(b.numpy(), (np.floor(a.numpy()).view("float32")))

    check_c()


def test_round():
    nn = 1024

    @I.ir_module
    class Module:
        @T.function
        def test_round(
            A: T.Tensor((1024,), "float32"),
            B: T.Tensor((1024,), "float32"),
        ):
            T.func_attr({"tirx.noalias": True})
            for i0 in range(1024):
                B[i0] = T.round(A[i0])

    def check_c():
        mhost = tvm_tirx.compile(Module, target="c")
        temp = utils.tempdir()
        path_dso = temp.relpath("temp.so")
        mhost.export_library(path_dso)
        m = tvm_tirx.runtime.load_module(path_dso)
        fround = m["test_round"]
        dev = tvm_tirx.cpu(0)
        n = nn
        # Exact midpoints first: this is where ties-to-even (np.round, and the
        # semantics every other backend and the constant folder use) differs
        # from ties-away-from-zero. np.random.rand never produces them, so the
        # random tail alone cannot exercise the tie rule.
        midpoints = np.array([0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5], dtype="float32")
        a_np = np.concatenate(
            [midpoints, np.random.rand(n - len(midpoints)).astype("float32")]
        ).astype("float32")
        a = tvm_tirx.runtime.tensor(a_np, dev)
        b = tvm_tirx.runtime.tensor(np.zeros(n, dtype="float32"), dev)
        fround(a, b)
        tvm_tirx.testing.assert_allclose(b.numpy(), (np.round(a.numpy()).view("float32")))

    check_c()


def test_min_max_reads_after_store():
    @I.ir_module
    class Module:
        # Keep both reads in one SSA cache scope, without public ABI checks.
        @T.function(private=True)
        def check(p: T.handle("float32"), o: T.handle("float32")):
            P = T.decl_tensor(p, ty_args=[T.Tensor((1,), "float32", data=p)])
            Out = T.decl_tensor(o, ty_args=[T.Tensor((2,), "float32", data=o)])
            Out[0] = T.max(P[0], T.float32(0))
            P[0] = 8.0
            Out[1] = T.max(P[0], T.float32(0))

        @T.function
        def main(P: T.Tensor((1,), "float32"), Out: T.Tensor((2,), "float32")):
            Module.check(P.data, Out.data)

    executable = tvm_tirx.compile(Module, target="c")
    data = tvm_tirx.runtime.tensor(np.ones(1, dtype="float32"))
    output = tvm_tirx.runtime.empty((2,), "float32")
    executable(data, output)
    np.testing.assert_array_equal(output.numpy(), [1, 8])


def test_subroutine_call():
    @I.ir_module
    class Module:
        @T.function
        def main(A: T.Tensor(1, dtype="float32")):
            Module.subroutine(A.data)

        @T.function(private=True)
        def subroutine(A_data: T.handle("float32")):
            A = T.decl_tensor(A_data, ty_args=[T.Tensor(1, "float32", data=A_data)])
            A[0] = 42.0

    built = tvm_tirx.compile(Module, target="c").mod

    source = built.inspect_source()
    assert source.count("__tvm_ffi_main(void*") == 2, (
        "Expected two occurrences, for forward-declaration and definition"
    )
    assert source.count("subroutine(float*") == 2, (
        "Expected two occurrences, for forward-declaration and definition"
    )
    assert source.count("subroutine(") == 3, (
        "Expected three occurrences, for forward-declaration, definition, and call from main."
    )


def test_workspace_allocation_cast():
    @I.ir_module
    class Module:
        @T.function
        def main(A: T.Tensor((256,), "float32")):
            workspace = T.alloc_tensor(ty_args=[T.Tensor((256,), "float32", scope="global")])
            for i in range(256):
                workspace[i] = A[i]
            for i in range(256):
                A[i] = workspace[i]

    built = tvm_tirx.compile(Module, target="c").mod
    assert "((float*)TVMBackendAllocWorkspace(" in built.inspect_source()

    temp = utils.tempdir()
    tvm_tirx.codegen.Executable(built).export_library(temp.relpath("workspace.so"))


def test_local_alloc_buffer_uses_plain_c_pointer():
    @I.ir_module
    class Module:
        @T.function
        def main(A: T.Tensor((1,), "float32")):
            B = T.alloc_tensor(ty_args=[T.Tensor((1,), "float32", scope="local")])
            for i in range(1):
                B[i] = A[i] + T.float32(1)
                A[i] = B[i]

    built = tvm_tirx.compile(Module, target="c").mod
    assert "local float*" not in built.inspect_source()

    temp = utils.tempdir()
    path_dso = temp.relpath("local_alloc.so")
    tvm_tirx.codegen.Executable(built).export_library(path_dso)
    loaded = tvm_tirx.runtime.load_module(path_dso)

    data = tvm_tirx.runtime.tensor(np.array([1.0], dtype="float32"))
    loaded["main"](data)
    tvm_tirx.testing.assert_allclose(data.numpy(), np.array([2.0], dtype="float32"))


def test_vector_pointer_uses_byte_offset():
    buffer = tvm_tirx.tirx.Var("A", tvm_tirx.tirx.TensorType((8,), "float32x2"))
    pointer = tvm_tirx.tirx.ptr_byte_offset(buffer.data, 16, ty=buffer.data.ty)
    body = tvm_tirx.ir.Evaluate(tvm_tirx.tirx.call_extern("consume", pointer, ty="void"))
    func = tvm_tirx.tirx.Function([buffer], body).with_attr("global_symbol", "main")

    source = tvm_tirx.compile(tvm_tirx.IRModule.from_expr(func), target="c").mod.inspect_source()
    call = next(line.strip() for line in source.splitlines() if line.strip().startswith("consume("))
    assert "int32_t2" not in call
    assert "float2*" in call
    assert " + 16" in call


def test_if_then_else_avoids_extraneous_parentheses():
    @I.ir_module
    class Module:
        @T.function
        def main(A: T.Tensor((8,), "int32"), B: T.Tensor((8,), "int32")):
            for i in range(8):
                B[i] = T.if_then_else(i == 0, 1, A[i])

    built = tvm_tirx.compile(Module, target="c").mod
    source = built.inspect_source()
    assert "if ((" not in source, (
        "Generated code contains extraneous parentheses in the if condition, "
        "which triggers clang's -Wparentheses-equality warning"
    )

    temp = utils.tempdir()
    path_dso = temp.relpath("if_then_else.so")
    tvm_tirx.codegen.Executable(built).export_library(path_dso)
    loaded = tvm_tirx.runtime.load_module(path_dso)

    a = tvm_tirx.runtime.tensor(np.arange(8, dtype="int32"))
    b = tvm_tirx.runtime.tensor(np.zeros(8, dtype="int32"))
    loaded["main"](a, b)
    tvm_tirx.testing.assert_allclose(
        b.numpy(), np.where(np.arange(8) == 0, 1, np.arange(8)).astype("int32")
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_min_max_nan_preserving(dtype):
    n = 12
    nan = float("nan")
    infinity = float("inf")

    @T.function
    def main(A: T.Tensor((n,), dtype), B: T.Tensor((n,), dtype), C: T.Tensor((14, n), dtype)):
        for i in range(n):
            # Rows 0-4: min(a, b), min(0, a), min(a, 0), min(NaN, a), min(a, NaN).
            C[0, i] = T.min(A[i], B[i])
            C[1, i] = T.min(T.cast(0, dtype), A[i])
            C[2, i] = T.min(A[i], T.cast(0, dtype))
            C[3, i] = T.min(T.cast(nan, dtype), A[i])
            C[4, i] = T.min(A[i], T.cast(nan, dtype))
            # Rows 5-9: max with the same operand pairs.
            C[5, i] = T.max(A[i], B[i])
            C[6, i] = T.max(T.cast(0, dtype), A[i])
            C[7, i] = T.max(A[i], T.cast(0, dtype))
            C[8, i] = T.max(T.cast(nan, dtype), A[i])
            C[9, i] = T.max(A[i], T.cast(nan, dtype))
            # Rows 10-11: parentheses for general and constant max inside arithmetic.
            C[10, i] = T.max(A[i], B[i]) + T.cast(1, dtype)
            C[11, i] = T.max(T.cast(0, dtype), A[i]) + T.cast(1, dtype)
            # Rows 12-13: positive and negative infinity constants.
            C[12, i] = T.min(A[i], T.cast(infinity, dtype))
            C[13, i] = T.max(A[i], T.cast(-infinity, dtype))

    compiled = tvm_tirx.compile(main, target="c")
    a = np.array([np.nan, 1, np.nan, 0.0, -0.0, 3, 2, -5, np.inf, -np.inf, 1, -1], dtype=dtype)
    b = np.array([1, np.nan, np.nan, -0.0, 0.0, 2, 2, -4, 1, 1, np.inf, -np.inf], dtype=dtype)
    out = tvm_tirx.runtime.empty((14, n), dtype)
    compiled(tvm_tirx.runtime.tensor(a), tvm_tirx.runtime.tensor(b), out)

    zero, nan_array = np.zeros_like(a), np.full_like(a, np.nan)
    operand_pairs = ((a, b), (zero, a), (a, zero), (nan_array, a), (a, nan_array))
    expected_by_op = {}
    for name, compare in (("min", np.less), ("max", np.greater)):
        expected_by_op[name] = [
            np.where(compare(lhs, rhs) | np.isnan(lhs), lhs, rhs) for lhs, rhs in operand_pairs
        ]
    expected = expected_by_op["min"] + expected_by_op["max"]
    max_ab, max_zero_a = expected_by_op["max"][:2]
    expected.extend([max_ab + np.ones_like(a), max_zero_a + np.ones_like(a)])
    # min(a, +Inf) and max(a, -Inf) both preserve a, including NaNs and signed zero.
    expected.extend([a, a])
    expected = np.asarray(expected, dtype=dtype)
    got = out.numpy()
    nan_mask = np.isnan(expected)
    np.testing.assert_array_equal(np.isnan(got), nan_mask)
    # NaN payloads may be canonicalized; preserve exact non-NaN values and signed zero.
    uint_dtype = f"uint{a.dtype.itemsize * 8}"
    np.testing.assert_array_equal(
        got.view(uint_dtype)[~nan_mask], expected.view(uint_dtype)[~nan_mask]
    )


def test_unsupported_vector_diagnostic():
    from tvm_tirx import ir, tirx
    from tvm_tirx.ir import prim

    value = prim.Broadcast(prim.const(1.0, "float32"), 17)
    var = ir.Var("bad_value", ir.PrimType("float32x17"))
    func = tirx.Function([], ir.Bind(var, value)).with_attr("global_symbol", "main")
    mod = tvm_tirx.IRModule({"main": func})
    with pytest.raises(RuntimeError, match="Cannot convert type float32x17 to C type") as caught:
        tvm_tirx.codegen.build_module(mod, "c")

    message = str(caught.value)
    assert "Error in codegen: c" in message
    assert message.count("Location (TVMScript):") == 1
    expression = "T.Broadcast(T.float32(1.0), 17)"
    lines = message.splitlines()
    index = next(i for i, line in enumerate(lines) if expression in line)
    start = lines[index].index(expression)
    assert lines[index + 1] == " " * start + "^" * len(expression)


@pytest.mark.parametrize(
    "message,index",
    [
        ('"\\\n', 0),
        ("\0" + "7", 0),
        ("éF", 1),
        ("??=", 0),
    ],
)
def test_string_literal_escapes(message, index, tmp_path):
    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if compiler is None:
        pytest.skip("A C11 compiler is required")
    expected = message.encode("utf-8")
    size = len(expected)

    @T.function
    def read_literal(Out: T.Tensor((1,), "uint8")):
        data = T.decl_tensor(
            T.reinterpret(message, ty=T.Ptr("uint8")), ty_args=[T.Tensor((size,), "uint8")]
        )
        # The chosen index stays in bounds even if a broken escape shortens the literal.
        Out[0] = data[index]

    compiled = tvm_tirx.compile(read_literal, target="c")
    path = str(tmp_path / "literal.so")
    compiled.export_library(path, cc=compiler, options=["-std=c11"])
    loaded = tvm_tirx.runtime.load_module(path)
    out = tvm_tirx.runtime.tensor(np.zeros(1, dtype="uint8"))
    loaded["read_literal"](out)
    assert out.numpy()[0] == expected[index]


def test_call_extern_header():
    @T.function
    def string_length() -> T.uint64:
        return T.call_extern("strlen", "abc", ty="uint64", attrs={"c_header": "string.h"})

    executable = tvm_tirx.compile(string_length, target="c")
    assert "#include <string.h>" in executable.mod.inspect_source()
    assert executable() == 3


def test_decl_tensor_stack_initializer():
    @T.function
    def stack_initializer(Out: T.Tensor((2,), "int64")):
        local = T.decl_tensor(T.stack_alloca("shape", 2), ty_args=[T.Tensor((2,), "int64")])
        local[0] = T.int64(17)
        local[1] = T.int64(23)
        Out[0] = local[0]
        Out[1] = local[1]

    executable = tvm_tirx.compile(stack_initializer, target="c")
    out = tvm_tirx.runtime.tensor(np.zeros(2, dtype="int64"))
    executable(out)
    np.testing.assert_array_equal(out.numpy(), [17, 23])


if __name__ == "__main__":
    tvm_tirx.testing.main()
