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
"""Finite host dispatch, specialization boundaries and packed-entry checks."""

from __future__ import annotations

# ruff: noqa: F821 -- T.jit evaluates tensor annotations with the constexpr bindings.
import ctypes

import numpy as np
import pytest

import tvm_tirx as tx
from tvm_tirx.script import tirx as T
from tvm_tirx.testing import env

llvm = pytest.mark.skipif(not env.has_llvm(), reason="requires LLVM")
n = T.dynamic("n", "int64")
types = [T.float32, T.int32]
dims = {T.float32: [8, 16], T.int32: [16]}
pairs = [(dt, size) for dt in types for size in dims[dt]]


@T.jit
def add_one(x: T.Tensor((n,), DT), y: T.Tensor((n,), DT), *, DT: T.constexpr):
    for i in range(n):
        y[i] = x[i] + T.Cast(DT, 1)


@T.jit
def tagged(
    x: T.Tensor((N,), DT),
    y: T.Tensor((N,), T.int32),
    *,
    DT: T.constexpr,
    N: T.constexpr,
    tag: T.constexpr = 1,
):
    for i in range(N):
        y[i] = T.Cast("int32", x[i]) + tag


def test_equivalent_entries_and_roundtrip():
    @T.function
    def scoped(x: T.TensorView, y: T.TensorView):
        with T.dispatch(x.dtype, types) as dt:
            add_one(x, y, DT=dt)

    inferred = add_one.dispatch(DT=types)
    tx.ir.assert_structural_equal(scoped.body, inferred.body, map_free_vars=True)
    parsed = tx.script.from_source(inferred.script(), extra_vars={"T": T})
    tx.ir.assert_structural_equal(inferred, parsed)


@llvm
def test_inferred_entry():
    exe = tx.compile(add_one.dispatch(DT=types), target="llvm")
    for dt in types:
        for size in [0, 1, 17]:
            a = np.arange(size, dtype=str(dt))
            x = tx.runtime.tensor(a)
            y = tx.runtime.empty(a.shape, str(dt))
            exe(x, y)
            np.testing.assert_array_equal(y.numpy(), a + 1)
    x = tx.runtime.tensor(np.arange(8, dtype="float32"))
    y = tx.runtime.tensor(np.zeros(8, dtype="float32"))
    with pytest.raises(TypeError, match="dtype"):
        exe(x, tx.runtime.empty((8,), "int32"))
    with pytest.raises(ValueError, match="shape"):
        exe(x, tx.runtime.empty((9,), "float32"))
    with pytest.raises(ValueError, match="ndim"):
        exe(x, tx.runtime.empty((2, 4), "float32"))
    with pytest.raises(ValueError, match="Unsupported dispatch"):
        exe(tx.runtime.empty((8,), "int16"), y)
    for invalid in [None, 42, "text", ctypes.c_void_p(1)]:
        with pytest.raises(TypeError, match="Tensor"):
            exe(invalid, y)
    np.testing.assert_array_equal(y.numpy(), np.zeros(8))
    exe(x, y)
    np.testing.assert_array_equal(y.numpy(), x.numpy() + 1)


@llvm
def test_sparse_selection():
    @T.function
    def nested(x: T.TensorView, y: T.TensorView):
        with T.dispatch(x.dtype, types) as dt:
            with T.dispatch(x.shape[-1], dims[dt]) as size:
                tagged(x, y, DT=dt, N=size, tag=size)

    @T.function
    def sparse(x: T.TensorView, y: T.TensorView):
        with T.dispatch((x.dtype, x.shape[0]), pairs) as (dt, size):
            tagged(x, y, DT=dt, N=size, tag=size)

    for func in [nested, sparse]:
        exe = tx.compile(func, target="llvm")
        with pytest.raises(ValueError, match="axis"):
            exe(tx.runtime.empty((), "float32"), tx.runtime.empty((8,), "int32"))
        with pytest.raises(ValueError, match="Unsupported dispatch"):
            exe(tx.runtime.empty((8,), "int32"), tx.runtime.empty((8,), "int32"))
        for dt, size in pairs:
            a = np.arange(size, dtype=str(dt))
            y = tx.runtime.empty((size,), "int32")
            exe(tx.runtime.tensor(a), y)
            np.testing.assert_array_equal(y.numpy(), a + size)


@llvm
def test_product_dispatch():
    exe = tx.compile(tagged.dispatch(DT=types, N=[8, 16]), target="llvm")
    for dt in types:
        for size in [8, 16]:
            a = np.arange(size, dtype=str(dt))
            y = tx.runtime.empty((size,), "int32")
            exe(tx.runtime.tensor(a), y)
            np.testing.assert_array_equal(y.numpy(), a + 1)


@llvm
def test_rejoin_and_repeated_calls():
    @T.jit
    def inc(x: T.Tensor((n,), T.int32), delta: T.int32, *, plus: T.constexpr):
        for i in range(n):
            if T.constexpr(plus):
                x[i] = x[i] + delta
            else:
                x[i] = x[i] - delta

    @T.function
    def run(x: T.TensorView, flag: T.bool, delta: T.int32):
        with T.dispatch(flag, [True, False]) as positive:
            inc(x, delta, plus=positive)
        inc(x, 1, plus=True)

    exe = tx.compile(run, target="llvm")
    a = np.arange(8, dtype="int32")
    x = tx.runtime.tensor(a)
    exe(x, True, 4)
    np.testing.assert_array_equal(x.numpy(), a + 5)
    exe(x, False, 4)
    np.testing.assert_array_equal(x.numpy(), a + 2)


def test_invalid_cases():
    with pytest.raises(ValueError, match="Ambiguous"):
        tagged.dispatch(DT=types, N=[8], tag=[1, 2])
    with pytest.raises(ValueError, match="sequence"):
        add_one.dispatch(DT=T.float32)
    with pytest.raises(ValueError, match="at least one"):
        add_one.dispatch(DT=[])
    with pytest.raises(ValueError, match="Duplicate"):
        T.dispatch(T.int32(), [1, 1])
    with pytest.raises(ValueError, match="tuple"):
        T.dispatch((T.int32(), T.int32()), [(1,)])
    with pytest.raises(ValueError, match="out of range"):
        T.dispatch(T.int8(), [128])
    with pytest.raises(TypeError, match="boolean"):
        T.dispatch(T.bool(), [1])


@pytest.mark.gpu
@pytest.mark.skipif(not env.has_cuda() or not env.has_llvm(), reason="requires CUDA and LLVM")
def test_cuda_dispatch():
    @T.jit
    def add(x: T.Tensor((N,), DT), y: T.Tensor((N,), DT), *, DT: T.constexpr, N: T.constexpr):
        with T.device_entry(launch=T.cuda.LaunchConfig(grid=N // 32, block=32)):
            i = T.cuda.block_idx("x") * 32 + T.cuda.thread_idx("x")
            y[i] = x[i] + T.Cast(DT, 1)

    target = tx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host="llvm")
    exe = tx.compile(add.dispatch(DT=[T.float16, T.float32], N=[32, 64]), target=target)
    dev = tx.cuda(0)
    for dt in ["float16", "float32"]:
        for size in [32, 64]:
            a = np.arange(size, dtype=dt)
            y = tx.runtime.empty((size,), dt, dev)
            exe(tx.runtime.tensor(a, dev), y)
            np.testing.assert_array_equal(y.numpy(), a + 1)


@llvm
def test_sparse_integer_selection():
    # Large non-contiguous domains should stay shallow and preserve holes.
    choices = [17, -2, 9, 11, 42, 6, 0]

    @T.function
    def choose(k: T.int32, y: T.Tensor((1,), T.int32)):
        with T.dispatch(k, choices) as value:
            y[0] = value + 1

    exe = tx.compile(choose, target="llvm")
    y = tx.runtime.empty((1,), "int32")
    for key in choices:
        exe(key, y)
        assert y.numpy()[0] == key + 1
    for key in [-3, 1, 43]:
        with pytest.raises(ValueError, match="Unsupported dispatch"):
            exe(key, y)


@llvm
def test_metadata():
    @T.function
    def describe(x: T.TensorView, y: T.Tensor((3,), T.int64)):
        y[0] = T.Cast("int64", x.ndim)
        y[1] = x.shape[-1]
        y[2] = x.strides[0]

    exe = tx.compile(describe, target="llvm")
    y = tx.runtime.empty((3,), "int64")
    exe(tx.runtime.empty((3, 5), "float32"), y)
    np.testing.assert_array_equal(y.numpy(), [2, 5, 5])


@llvm
def test_required_guards_survive_disable_assert():
    import ctypes

    @T.function
    def choose(k: T.int32, y: T.Tensor((1,), T.int32)):
        with T.dispatch(k, [1, 2]) as value:
            y[0] = value

    with tx.ir.transform.PassContext(config={"tirx.disable_assert": True}):
        scalar = tx.compile(choose, target="llvm")
        typed = tx.compile(add_one.dispatch(DT=types), target="llvm")
    out = tx.runtime.tensor(np.zeros(1, dtype="int32"))
    with pytest.raises(ValueError, match="Unsupported dispatch"):
        scalar(3, out)
    # An opaque pointer is not a DLTensor, even for a typed output of a scalar dispatch.
    storage = ctypes.create_string_buffer(128)
    with pytest.raises(TypeError, match="Tensor"):
        scalar(1, ctypes.cast(storage, ctypes.c_void_p))
    with pytest.raises(TypeError, match="Tensor"):
        typed(None, out)
    with pytest.raises(TypeError, match="dtype"):
        typed(tx.runtime.empty((1,), "float32"), out)
    assert out.numpy()[0] == 0


@llvm
def test_independent_local_dispatch():
    """Two local selections build 2 + 3 bodies and execute one of each."""
    visited = []

    def record(value):
        visited.append(value)

    @T.function
    def run(first: T.int32, second: T.int32, y: T.Tensor((1,), T.int32)):
        y[0] = 0
        with T.dispatch(first, [2, 3]) as a:
            record(a)
            y[0] = a
        with T.dispatch(second, [10, 20, 30]) as b:
            record(b)
            y[0] = y[0] + b
        y[0] = y[0] * 2

    assert sorted(visited) == [2, 3, 10, 20, 30]
    exe = tx.compile(run, target="llvm")
    out = tx.runtime.empty((1,), "int32")
    for a in [2, 3]:
        for b in [10, 20, 30]:
            exe(a, b, out)
            assert out.numpy()[0] == (a + b) * 2


def test_view_boundaries():
    with pytest.raises(ValueError, match="packed entry"):

        @T.function(private=True)
        def private(x: T.TensorView):
            T.evaluate(x.ndim)

    with pytest.raises(TypeError, match="TensorView"):

        @T.function
        def opaque(x: T.handle, y: T.TensorView):
            add_one(x, y, DT=T.float32)

    with pytest.raises(TypeError, match="void specialization"):

        @T.jit
        def returns(x: T.Tensor((1,), DT), *, DT: T.constexpr) -> T.int32:
            return T.int32(7)

        returns.dispatch(DT=types)


@llvm
def test_failing_leaf_does_not_fall_through():
    @T.jit
    def checked(x: T.Tensor((n,), T.int32), *, fail: T.constexpr):
        if T.constexpr(fail):
            assert n > 16, "selected leaf failed"
        x[0] = 42

    @T.function
    def run(x: T.TensorView, flag: T.bool):
        with T.dispatch(flag, [False, True]) as fail:
            checked(x, fail=fail)

    exe = tx.compile(run, target="llvm")
    x = tx.runtime.tensor(np.zeros(8, dtype="int32"))
    with pytest.raises(RuntimeError, match="selected leaf failed"):
        exe(x, True)
    assert x.numpy()[0] == 0
    exe(x, False)
    assert x.numpy()[0] == 42


@llvm
def test_shape_guard_is_lazy():
    @T.function
    def choose(x: T.TensorView, y: T.Tensor((1,), T.int64)):
        y[0] = T.if_then_else(
            x.ndim == 0,
            T.int64(1),
            T.if_then_else(x.shape[0] == 2, x.shape[-1], x.strides[0]),
        )

    y = tx.runtime.empty((1,), "int64")
    with tx.ir.transform.PassContext(config={"tirx.disable_assert": True}):
        exe = tx.compile(choose, target="llvm")
    for shape, expected in [((), 1), ((2, 5), 5), ((4, 3), 3)]:
        exe(tx.runtime.empty(shape, "float32"), y)
        assert y.numpy()[0] == expected


@llvm
def test_only_required_checks_survive():
    @T.jit
    def checked(x: T.Tensor((N,), T.int32), *, N: T.constexpr):
        assert x[0] > 0, "optional user assertion"
        x[0] = N

    @T.function
    def select(x: T.TensorView, key: T.int8):
        with T.dispatch(key, [1, 2]) as size:
            checked(x, N=size)

    with tx.ir.transform.PassContext(config={"tirx.disable_assert": True}):
        exe = tx.compile(select, target="llvm")
    x = tx.runtime.tensor(np.zeros(1, dtype="int32"))
    for bad in [257, -255]:
        with pytest.raises(ValueError, match="out of range"):
            exe(x, bad)
    with pytest.raises(ValueError, match="shape"):
        exe(x, 2)
    assert x.numpy()[0] == 0
    exe(x, 1)
    assert x.numpy()[0] == 1


def test_device_scope_rejects_host_selection():
    with pytest.raises(ValueError, match="host scope"):

        @T.function
        def metadata(x: T.TensorView):
            with T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=1)):
                T.evaluate(x.ndim)

    with pytest.raises(ValueError, match="host scope"):

        @T.function
        def select(k: T.int32):
            with T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=1)):
                with T.dispatch(k, [1, 2]) as v:
                    T.evaluate(v)


def test_verify_device_access_after_binding():
    from tvm_tirx.tirx.compilation_pipeline import tirx_pipeline

    @T.jit
    def bad(x: T.Tensor((N,), T.int32), *, N: T.constexpr):
        x[0] = N

    @T.function
    def local(k: T.int32, x: T.TensorView):
        with T.dispatch(k, [1, 2]) as size:
            bad(x, N=size)

    target = tx.target.Target({"kind": "cuda", "arch": "sm_80"}, host="llvm")
    pipeline, _, _ = tirx_pipeline(prepare_only=True, target=target)
    for f in [bad.specialize(N=1), bad.dispatch(N=[1, 2]), local]:
        with pytest.raises(RuntimeError, match="outside a GPU kernel scope"):
            pipeline(tx.IRModule({"main": f}))


@llvm
def test_shared_shapes_and_fallback():
    @T.jit
    def same(
        x: T.Tensor((M, N), DT),
        y: T.Tensor((N, M), T.int32),
        scale: T.int32,
        *,
        DT: T.constexpr,
        M: T.constexpr,
        N: T.constexpr,
    ):
        y[0, 0] = scale * M + N

    choices = [2, 3, 4]
    func = same.dispatch(DT=types, M=choices, N=choices)
    # Two alignment checks per dtype, independent of the number of shapes.
    assert func.script().count("Misaligned Tensor data") == 2 * len(types)
    exe = tx.compile(func, target="llvm")
    for m in choices:
        for size in choices:
            x = tx.runtime.empty((m, size), "float32")
            y = tx.runtime.empty((size, m), "int32")
            exe(x, y, 10)
            assert y.numpy()[0, 0] == m * 10 + size
            with pytest.raises(ValueError, match="shape"):
                exe(x, tx.runtime.empty((size, m + 1), "int32"), 10)

    @T.jit
    def related(x: T.Tensor((N,), T.int32), y: T.Tensor((N + 1,), T.int32), *, N: T.constexpr):
        y[N] = N

    # N+1 is correlated with the selector, but cannot use the selector as its extent.
    run = tx.compile(related.dispatch(N=choices), target="llvm")
    x = tx.runtime.empty((2,), "int32")
    with pytest.raises(ValueError, match="shape"):
        run(x, tx.runtime.empty((4,), "int32"))
    y = tx.runtime.empty((3,), "int32")
    run(x, y)
    assert y.numpy()[2] == 2


def test_batch_transpilation(monkeypatch):
    from tvm_tirx.script.parser import entry

    count = 0
    acquire = entry.acquire_source

    @T.jit
    def stamp(x: T.Tensor((N,), T.int32), *, N: T.constexpr):
        x[0] = N

    def record(*args, **kwargs):
        nonlocal count
        if args[0] is stamp.func:
            count += 1
        return acquire(*args, **kwargs)

    monkeypatch.setattr(entry, "acquire_source", record)
    stamp.dispatch(N=range(1, 17))
    assert count == 1
    stamp.dispatch(N=range(1, 17))
    assert count == 1
    stamp.specialize(N=17)
    assert count == 2


def test_shared_kernel_preserves_launch_operands():
    import tvm_ffi

    @T.jit
    def store(x: T.Tensor((128,), T.int32), *, G: T.constexpr, B: T.constexpr):
        with T.device_entry(launch=T.cuda.LaunchConfig(grid=G, block=B)):
            x[T.cuda.thread_idx("x")] = 42

    @T.function
    def run(k: T.int32, x: T.TensorView):
        with T.dispatch(k, [1, 2]) as g:
            store(x, G=g, B=32)
        store(x, G=1, B=64)

    target = tx.target.Target({"kind": "cuda", "arch": "sm_80"}, host="llvm")
    tr = tx.tirx.transform
    mod = tx.ir.transform.Sequential(
        [tr.BindTarget(target), tr.TileDispatch(), tr.LowerTensorLayouts(), tr.SplitHostDevice()]
    )(tx.IRModule({"main": run}))
    devices = [f for f in mod.functions.values() if f.attrs.get("calling_conv") == 2]
    assert len(devices) == 2
    calls = []

    def collect(node):
        if isinstance(node, tx.ir.Call) and getattr(node.op, "name", "") == "tirx.call_ffi_kernel":
            calls.append(node)

    tvm_ffi.structural_walk(mod["main"], collect)
    assert len(calls) == 3
    assert calls[0].args[0].value == calls[1].args[0].value != calls[2].args[0].value
    assert [int(call.args[1 + call.attrs.num_kernel_args]) for call in calls] == [1, 2, 1]


@llvm
def test_nested_scalar_selection_and_while():
    @T.jit
    def tag(x: T.Tensor((N,), T.int32), flag: T.int32, *, N: T.constexpr):
        with T.dispatch(flag, [1, 2]) as value:
            x[0] = value + N

    exe = tx.compile(tag.dispatch(N=[8, 16]), target="llvm")
    x = tx.runtime.tensor(np.zeros(8, dtype="int32"))
    with pytest.raises(ValueError, match="out of range"):
        exe(x, 2**32 + 1)
    exe(x, 1)
    assert x.numpy()[0] == 9

    @T.function
    def loop(x: T.TensorView, y: T.Tensor((1,), T.int64)):
        y[0] = T.int64(0)
        while y[0] < T.if_then_else(x.ndim > 0, x.shape[-1], T.int64(0)):
            y[0] = y[0] + T.int64(1)

    run = tx.compile(loop, target="llvm")
    out = tx.runtime.empty((1,), "int64")
    for shape, expected in [((), 0), ((2, 3), 3)]:
        run(tx.runtime.empty(shape, "int32"), out)
        assert out.numpy()[0] == expected


@llvm
def test_large_stride_does_not_wrap():
    import tvm_ffi

    @T.jit
    def metadata_only(x: T.Tensor((N,), T.int32), *, N: T.constexpr):
        T.evaluate(0)

    # No element access. A 64-bit stride must not alias the compact stride 1.
    data = np.empty(32, dtype="int32")
    start = (-data.ctypes.data % 64) // data.itemsize
    view = np.lib.stride_tricks.as_strided(data[start:], (2,), ((2**32 + 1) * data.itemsize,))
    tensor = tvm_ffi.from_dlpack(view)
    for entry in [metadata_only.specialize(N=2), metadata_only.dispatch(N=[2, 4])]:
        with pytest.raises(ValueError, match="strides"):
            tx.compile(entry, target="llvm")(tensor)

    @T.jit
    def matrix(x: T.Tensor((N, N), T.int32), *, N: T.constexpr):
        T.evaluate(0)

    # The logical size wraps to zero in int32. Check alignment without touching data.
    size = 65536
    shape_only = np.lib.stride_tricks.as_strided(
        data[start + 1 :], (size, size), (size * data.itemsize, data.itemsize)
    )
    check = tx.compile(matrix.dispatch(N=[2, size]), target="llvm")
    with pytest.raises(ValueError, match="Misaligned"):
        check(tvm_ffi.from_dlpack(shape_only))
