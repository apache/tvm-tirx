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

from __future__ import annotations

import ctypes
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tvm_ffi

import tvm_tirx
import tvm_tirx.testing
from tvm_tirx.backend.cuda import build_cuda_host, export_cuda_host, jit_cuda_host
from tvm_tirx.script import ir as I
from tvm_tirx.script import tirx as T
from tvm_tirx.testing import env


def _wrapper():
    n = T.dynamic("n")

    @T.function
    def wrapper(x: T.Tensor((n,), T.float32), y: T.Tensor((n,), T.float32), threads: T.int32):
        if n > 0:
            T.cuda.launch(
                "add_one",
                T.ceildiv(n, threads),
                threads,
                (x.data, y.data, T.Cast("int32", n)),
            )

    return wrapper


def test_checked_cuda_dot_syntax():
    @T.function
    def dot(ptr: T.handle) -> T.int32:
        T.cuda.driver.cuInit(0)
        T.cuda.runtime.cudaGetLastError()
        T.cuda.driver.cuCtxGetCurrent(ptr)
        device = T.cuda.driver.cuDeviceGet(0)
        T.cuda.runtime.cudaSetDevice(device)
        return T.cuda.runtime.cudaGetDevice(out="int32")

    @T.function
    def named(ptr: T.handle) -> T.int32:
        T.cuda.driver("cuInit", 0)
        T.cuda.runtime("cudaGetLastError")
        T.cuda.driver("cuCtxGetCurrent", ptr)
        device = T.cuda.driver("cuDeviceGet", 0, out="int32")
        T.cuda.runtime("cudaSetDevice", device)
        return T.cuda.runtime("cudaGetDevice", out="int32")

    tvm_tirx.ir.assert_structural_equal(dot.body, named.body, map_free_vars=True)
    with pytest.raises(TypeError, match="cuInit expects"):
        T.cuda.driver.cuInit()
    with pytest.raises(TypeError, match="output pointer"):
        T.cuda.runtime.cudaGetDevice(1)
    with pytest.raises(TypeError, match=r"cudaGetDevice.*handle"):
        T.cuda.runtime.cudaGetDevice(out="handle")
    with pytest.raises(AttributeError):
        T.cuda.driver.raw


def test_kernel_signature():
    entry = T.cuda.kernel("ops.run", args=("handle", "int32"))
    x = T.Var("x", T.Tensor((32,), T.float32))
    a = T.cuda.launch(entry, 1, 32, (x, 32))
    b = T.cuda.launch("ops.run", 1, 32, (x.data, 32))
    tvm_tirx.ir.assert_structural_equal(a, b)
    with pytest.raises(TypeError, match=r"ops\.run argument 2 expects int32, got int64"):
        T.cuda.launch(entry, 1, 32, (x, T.int64(32)))
    with pytest.raises(TypeError, match=r"ops\.run argument 1 expects handle"):
        T.cuda.launch(entry, 1, 32, (32, 32))
    with pytest.raises(TypeError, match=r"ops\.run expects 2"):
        T.cuda.launch(entry, 1, 32, (x,))
    with pytest.raises(TypeError, match="ABI"):
        T.cuda.kernel("run", args=("int4",))
    T.cuda.launch(T.cuda.kernel("other.run", args=()), 1, 1)


def test_scoped_stream_operands():
    config = T.cuda.LaunchConfig(grid=1, block=32)

    @T.function
    def scoped(x: T.Tensor((32,), T.int32), a: T.handle, b: T.handle, event: T.handle):
        with T.cuda.stream(a):
            T.cuda.launch("ping", 1, 1)
            T.cuda.record_event(event)
            with T.cuda.stream(b):
                T.cuda.wait_event(event)
                T.cuda.launch("ping", 1, 1, stream=T.cuda.default_stream())
            with T.device_entry(launch=config):
                i = T.cuda.thread_idx("x")
                x[i] = 0
        T.cuda.launch("ping", 1, 1)

    @T.function
    def explicit(x: T.Tensor((32,), T.int32), a: T.handle, b: T.handle, event: T.handle):
        T.cuda.launch("ping", 1, 1, stream=a)
        T.cuda.driver("cuEventRecord", event, a)
        T.cuda.driver("cuStreamWaitEvent", b, event, 0)
        T.cuda.launch("ping", 1, 1, stream=T.cuda.default_stream())
        with T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32, stream=a)):
            i = T.cuda.thread_idx("x")
            x[i] = 0
        T.cuda.launch("ping", 1, 1)

    tvm_tirx.ir.assert_structural_equal(scoped.body, explicit.body, map_free_vars=True)
    assert config.stream is None
    with pytest.raises(TypeError, match="stream handle"):
        with T.cuda.stream(1):
            pass
    with pytest.raises(ValueError, match="stream="):
        T.cuda.record_event(T.cuda.default_stream())
    with pytest.raises(TypeError, match="event handle"):
        with T.cuda.stream(T.cuda.default_stream()):
            T.cuda.wait_event(1)
    with pytest.raises(ValueError, match="stream="):
        T.cuda.wait_event(T.cuda.default_stream())


@pytest.mark.parametrize("warm", [False, True])
def test_dispatch_stream_binding(warm):
    """Scoped and standalone calls can share a template in either construction order."""

    @T.jit
    def ping(*, threads: T.constexpr):
        T.cuda.launch("ping", 1, threads)

    if warm:
        ping.specialize(threads=32)

    @T.function
    def scoped(a: T.handle, b: T.handle):
        with T.cuda.stream(a):
            ping(threads=32)
            with T.cuda.stream(b):
                ping(threads=32)
            ping(threads=32)
        ping(threads=32)
        ping(threads=32)

    @T.function
    def explicit(a: T.handle, b: T.handle):
        T.cuda.launch("ping", 1, 32, stream=a)
        T.cuda.launch("ping", 1, 32, stream=b)
        T.cuda.launch("ping", 1, 32, stream=a)
        T.cuda.launch("ping", 1, 32)
        T.cuda.launch("ping", 1, 32)

    tvm_tirx.ir.assert_structural_equal(scoped.body, explicit.body, map_free_vars=True)
    assert not ping.specialize(threads=32).params


def test_launch_tensor_args():
    """Compact tensors and explicit pointers use the same kernel call IR."""
    n = T.dynamic("n")

    @T.function
    def short(x: T.Tensor((n,), T.float32), stream: T.handle, shared: T.int64):
        T.cuda.launch("a.ping", 1, 1, stream=T.cuda.default_stream())
        T.cuda.launch("b.work", (n, 2), 32, (x, n), stream=stream, dynamic_smem_bytes=shared)

    @T.function
    def explicit(x: T.Tensor((n,), T.float32), stream: T.handle, shared: T.int64):
        T.cuda.launch("a.ping", 1, 1, stream=T.reinterpret(T.uint64(0), ty="handle"))
        T.cuda.launch("b.work", (n, 2), 32, (x.data, n), stream=stream, dynamic_smem_bytes=shared)

    tvm_tirx.ir.assert_structural_equal(short.body, explicit.body, map_free_vars=True)
    parsed = tvm_tirx.script.from_source(short.script(), extra_vars={"T": T})
    tvm_tirx.ir.assert_structural_equal(short, parsed)


def test_launch_tensor_diagnostics():
    with pytest.raises(TypeError, match="block"):
        T.cuda.launch("ping", grid=1)
    with pytest.raises(ValueError, match=r"ping.*grid.*positive"):
        T.cuda.launch("ping", grid=0, block=1)
    tensor = T.Var("x", T.Tensor((8,), T.float32))
    for arg in (tensor, 1, {1, 2}, {1: 2}):
        with pytest.raises(TypeError, match="argument sequence"):
            T.cuda.launch("work", 1, 1, arg)
    packed = T.Var("args", tvm_tirx.ir.TupleType([tensor.ty]))
    with pytest.raises(TypeError, match=r"work argument 1.*tensor variable"):
        T.cuda.launch("work", 1, 1, packed)
    with pytest.raises(TypeError, match=r"work argument 1.*region"):
        T.cuda.launch("work", 1, 1, (tensor[1:3],))
    for ty in (
        T.Tensor((8,), T.float32, scope="shared"),
        T.Tensor((8,), T.float32, layout=T.TileLayout(T.S[8] + 1)),
    ):
        with pytest.raises(TypeError, match=r"work argument 2.*compact global tensor"):
            T.cuda.launch("work", 1, 1, (tensor, T.Var("y", ty)))


def test_launch_operands():
    """Tuple syntax and IR tuples pack the same dynamic operands as call_ffi_kernel."""
    n = T.dynamic("n", "int32")
    threads = T.dynamic("threads", "int32")
    stream = T.dynamic("stream", "handle")
    grid = (T.ceildiv(n, threads), n)
    config = T.cuda.LaunchConfig(grid=grid, block=threads, stream=stream, dynamic_smem_bytes=n)
    expected = tvm_tirx.tirx.op.call_ffi_kernel("run", n, launch=config)
    for make_tuple in (tuple, tvm_tirx.ir.Tuple):
        call = T.cuda.launch(
            "run",
            make_tuple(grid),
            make_tuple((threads,)),
            make_tuple((n,)),
            stream=stream,
            dynamic_smem_bytes=n,
        )
        tvm_tirx.ir.assert_structural_equal(call, expected)
    with pytest.raises(TypeError):
        T.cuda.launch("run", 1, 1, (), stream)
    with pytest.raises(ValueError, match="one to three"):
        T.cuda.launch("run", (1, 2, 3, 4), 1, ())


@pytest.mark.parametrize("host", ["c", "llvm"])
def test_packed_launch_without_cubin(host):
    """A launch config alone does not opt a packed call into direct CUDA lowering."""
    if host == "llvm" and not tvm_tirx.runtime.enabled("llvm"):
        pytest.skip("LLVM is unavailable")

    @T.function
    def packed():
        T.call_ffi_kernel(
            "test_packed_launch", 7, launch=T.cuda.LaunchConfig(grid=1, block=32), ty="void"
        )

    seen = []

    @tvm_ffi.register_global_func("test_packed_launch")
    def record(*args):
        seen.append(args)
        return 0

    try:
        target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100"}, host=host)
        tvm_tirx.compile(packed, target=target)["packed"]()
        assert seen == [(7, 1, 1, 1, 32, 1, 1)]
    finally:
        tvm_ffi.registry.remove_global_func("test_packed_launch")


@pytest.mark.parametrize("target", [None, "llvm", "c"])
def test_checked_calls_require_cuda(target):
    @T.function
    def checked():
        T.cuda.runtime("cudaSetDevice", -1)
        T.cuda.driver("cuInit", 0)

    with pytest.raises(ValueError, match="CUDA device target"):
        tvm_tirx.compile(checked, target=target)


def test_cubin_diagnostics():
    for invalid in ("not valid", "x.", ".run", "a.b.run", "1x.run", "x.bad-name"):
        with pytest.raises(ValueError, match="CUDA kernel symbol"):
            T.cuda.launch(invalid, 1, 1, ())

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100"}, host="cuda_host")
    wrapper = _wrapper()
    with pytest.raises(ValueError, match="CUDA ELF cubin"):
        export_cuda_host(tvm_tirx.compile(wrapper, target=target).mod, cubin=b"invalid")

    if sys.platform != "linux":
        return

    # Only the ELF header is inspected before rejecting these inputs.
    header = bytearray(64)
    header[:7] = b"\x7fELF\x02\x01\x01"
    host = target.with_host("c")
    mod = tvm_tirx.IRModule.from_expr(wrapper)
    for invalid in (b"\x7fELF", bytes(header), "file.cubin"):
        with pytest.raises(ValueError, match="CUDA ELF cubin"):
            tvm_tirx.compile(mod.with_attr("cuda.cubin", invalid), target=host)
    header[18:20] = (190).to_bytes(2, "little")
    image = bytes(header)
    for images, message in (
        ({}, "at least one image"),
        ({"bad.name": image}, "cubin symbol"),
        ({"": image}, "cubin symbol"),
        ({"good": image, "bad": b"bad"}, "CUDA ELF cubin.*bad"),
        ({"a": image, "b": image}, "Ambiguous CUDA kernel add_one"),
    ):
        with pytest.raises(ValueError, match=message):
            tvm_tirx.compile(mod.with_attr("cuda.cubin", images), target=host)

    @T.function
    def unknown():
        T.cuda.launch("missing.run", 1, 1, ())

    with pytest.raises(ValueError, match=r"missing\.run.*cuda\.cubin"):
        tvm_tirx.compile(unknown, target=host)

    with pytest.raises(ValueError, match=r"Unknown cubin symbol 'missing'.*missing\.run"):
        tvm_tirx.compile(
            tvm_tirx.IRModule.from_expr(unknown).with_attr("cuda.cubin", {"a": image}),
            target=host,
        )

    bound = mod.with_attr("cuda.cubin", image)
    with pytest.raises(ValueError, match="CUDA device target"):
        tvm_tirx.compile(bound, target="c")
    with pytest.raises(ValueError, match="C or LLVM"):
        tvm_tirx.compile(bound, target=target)

    imported = tvm_tirx.compile(wrapper, target=target).mod
    with pytest.raises(ValueError, match="external runtime modules"):
        tvm_tirx.compile(bound.with_attr("external_mods", [imported]), target=host)

    @T.function
    def cross_stream(x: T.Tensor((32,), T.int32), s: T.handle):
        tmp = T.alloc_tensor(ty_args=[T.Tensor((32,), T.int32)])
        T.cuda.launch("copy", 1, 32, (x.data, tmp.data))
        T.cuda.launch("copy", 1, 32, (tmp.data, x.data), stream=s)

    workspace = tvm_tirx.IRModule.from_expr(cross_stream).with_attr("cuda.cubin", image)
    with pytest.raises(ValueError, match="single stream"):
        tvm_tirx.compile(workspace, target=host)

    @T.function
    def different_streams(k: T.int32, a: T.handle, b: T.handle):
        tmp = T.alloc_tensor(ty_args=[T.Tensor((32,), T.int32)])
        with T.dispatch(k, [0, 1]) as index:
            with T.cuda.stream((a, b)[index]):
                T.cuda.launch("fill", 1, 32, (tmp,))

    workspace = tvm_tirx.IRModule.from_expr(different_streams).with_attr("cuda.cubin", image)
    with pytest.raises(ValueError, match="single stream"):
        tvm_tirx.compile(workspace, target=host)

    @T.function
    def escape(x: T.Tensor((32,), T.int32)):
        tmp = T.alloc_tensor(ty_args=[T.Tensor((32,), T.int32)])
        T.evaluate(T.call_extern("save_pointer", tmp.data, ty="int32"))
        T.cuda.launch("copy", 1, 32, (x, tmp))

    escaped = tvm_tirx.IRModule.from_expr(escape).with_attr("cuda.cubin", image)
    with pytest.raises(ValueError, match="preallocated tensor"):
        tvm_tirx.compile(escaped, target=host)

    @T.function
    def cooperative(x: T.Tensor((1,), T.int32)):
        T.cuda.launch("fill", 1, 1, (x.data,), cooperative=True)

    bound_cooperative = tvm_tirx.IRModule.from_expr(cooperative).with_attr("cuda.cubin", image)
    with pytest.raises(ValueError, match=r"Unsupported direct CUDA launch attributes.*cooperative"):
        tvm_tirx.compile(bound_cooperative, target=host)


@pytest.mark.parametrize("named", [False, True])
def test_cubin_module_metadata(named):
    """The image is binary metadata. An ordinary diagnostic should not dump it."""
    image = bytes(range(256)) * 4
    images = {"a": image, "b": image[::-1]} if named else image
    entry = "a.ping" if named else "ping"

    @I.ir_module
    class Program:
        I.module_attrs({"cuda.cubin": images})

        @T.function
        def main():
            T.cuda.launch(entry, 1, 1)

    assert "Metadata omitted" in Program.script()
    parsed = tvm_tirx.script.from_source(
        Program.script(show_meta=True), extra_vars={"I": I, "T": T}
    )
    tvm_tirx.ir.assert_structural_equal(Program, parsed)
    value = parsed.get_attr("cuda.cubin")
    assert (dict(value) if named else value) == images


def _lower_host(wrapper, images):
    from tvm_tirx.backend.cuda.transform import LowerCUDAHostLaunch
    from tvm_tirx.tirx._compile import _split_host_device_modules

    mod = tvm_tirx.IRModule.from_expr(wrapper)
    target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_80"}, host="c")
    pipeline, finalize_host, _ = tvm_tirx.tirx.get_default_tir_pipeline(
        target, mod, target_to_bind=target
    )
    host, devices = _split_host_device_modules(pipeline(mod))
    assert not devices and "call_ffi_kernel" in host.script()
    lowered = LowerCUDAHostLaunch(images)(host)
    assert tvm_tirx.tirx.analysis.check_well_formed(lowered)
    assert "call_ffi_kernel" not in lowered.script()
    assert "cuda_check" not in lowered.script()
    return finalize_host()(lowered)


def test_validate_block_before_launch_operands():
    @T.function
    def argument(n: T.int32, threads: T.int32):
        T.cuda.launch("work", 1, threads, (T.ceildiv(n, threads),))

    @T.function
    def repeated(n: T.int32, threads: T.int32):
        T.cuda.launch("work", T.ceildiv(n, threads), threads, (T.ceildiv(n, threads),))

    # The repeated operand must not be hoisted above the guard by CSE.
    for wrapper in (argument, repeated):
        lowered = _lower_host(wrapper, b"image")
        c = tvm_tirx.codegen.build_module(lowered, tvm_tirx.target.Target("c")).inspect_source()
        assert c.index("block.x must be positive") < c.index("/ threads")


def test_launch_remaps_dynamic_tensor():
    """Flattening a 2D tensor can rebuild its definition during CSE."""
    height = T.dynamic("height", "int32")
    width = T.dynamic("width", "int32")

    @T.function
    def tile(x: T.Tensor((height, width), T.int32)):
        T.cuda.launch(
            "tile", (T.ceildiv(width, 16), T.ceildiv(height, 8)), (16, 8), (x, width, height)
        )

    _lower_host(tile, b"image")


def _mixed_host_source(func, images):
    """Run the normal split and host passes with stand-in device payloads."""
    from tvm_tirx.backend.cuda.transform.lower_host_launch import _lower_cuda_host_launch
    from tvm_tirx.tirx._compile import _split_host_device_modules

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_80"}, host="c")
    bind = tvm_ffi.get_global_func("tirx.backend.cuda.transform.BindCUDAHostCalls")
    mod = bind(tvm_tirx.IRModule.from_expr(func), images, True)
    prepare, finalize, _ = tvm_tirx.tirx.get_default_tir_pipeline(
        target, mod, target_to_bind=target
    )
    host, groups = _split_host_device_modules(prepare(mod))
    (device,) = groups.values()
    names = [f.attrs["global_symbol"] for f in device.functions.values()]
    lowered = _lower_cuda_host_launch(images, [(b"device", names)])(host)
    assert tvm_tirx.tirx.analysis.check_well_formed(lowered)
    return tvm_tirx.codegen.build_module(
        finalize()(lowered), tvm_tirx.target.Target("c")
    ).inspect_source()


def test_mixed_image_resolution():
    """A packed call, a cubin entry and an outlined kernel can all share a name."""
    from tvm_tirx.backend.cuda.transform.lower_host_launch import _lower_cuda_host_launch

    @T.function
    def pipeline(x: T.Tensor((32,), T.int32)):
        T.cuda.launch("pipeline_kernel", 1, 32, (x,))
        with T.launch_thread("threadIdx.x", 32) as tx:
            x[tx] = x[tx] + 1
        with T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32)):
            i = T.cuda.thread_idx("x")
            x[i] = x[i] * 2
        T.call_ffi_kernel("pipeline_kernel", 7, launch_params=[], ty="void")

    c = _mixed_host_source(pipeline, {"ops": b"user"})
    assert c.count("cuLaunchKernelEx(") == 3
    assert c.count("cuLibraryLoadData(") == c.count("cuLibraryUnload(") == 2
    assert "TVMFFIEnvModLookupFromImports" in c
    with pytest.raises(ValueError, match="Ambiguous CUDA kernel"):
        _mixed_host_source(pipeline, {"a": b"first", "b": b"other"})
    with pytest.raises(ValueError, match="Duplicate generated CUDA kernel"):
        _lower_cuda_host_launch({}, [(b"device", ["same"])] * 2)


def test_mixed_launch_guards_precede_cse():
    @T.function
    def repeated(x: T.Tensor((32,), T.int32), n: T.int32, threads: T.int32):
        T.cuda.launch("run", 1, 32, (x,))
        with T.device_entry(launch=T.cuda.LaunchConfig(grid=T.ceildiv(n, threads), block=threads)):
            i = T.cuda.thread_idx("x")
            x[i] = x[i] + 1
        with T.device_entry(launch=T.cuda.LaunchConfig(grid=T.ceildiv(n, threads), block=threads)):
            j = T.cuda.thread_idx("x")
            x[j] = x[j] + 1

    @T.function
    def legacy(x: T.Tensor((32,), T.int32), n: T.int32, threads: T.int32):
        with T.launch_thread("blockIdx.x", T.ceildiv(n, threads)) as bx:
            with T.launch_thread("threadIdx.x", threads) as tx:
                x[tx] = bx
        with T.launch_thread("blockIdx.x", T.ceildiv(n, threads)) as by:
            with T.launch_thread("threadIdx.x", threads) as ty:
                x[ty] = by + 1

    for func in (repeated, legacy):
        c = _mixed_host_source(func, {"ops": b"user"})
        name = func.attrs["global_symbol"]
        guard = c.index(f"{name}_kernel. block.x must be positive")
        assert guard < c.index("/ threads") and guard < c.index("% threads")


def test_launch_templates_keep_images_separate():
    """Reusing a template must not share the actual cubin across modules."""
    wrapper = _wrapper()
    images = [b"\x00first\xff", b"\x00other\xfe"]
    modules = [_lower_host(wrapper, {"main": image}) for image in images]
    for mod, image in zip(modules, images, strict=True):
        constants = []
        tvm_ffi.structural_walk(mod, (tvm_tirx.ir.GenericConst, constants.append))
        assert [const.value for const in constants] == [image]


def test_specialize_launch_sites():
    @T.function
    def sites(stream: T.handle, shared: T.int64):
        # An explicit null stream selects the CUDA default even under use_raw_stream.
        T.cuda.launch("a.ping", 1, 1, stream=T.cuda.default_stream())
        T.cuda.launch("a.other", 2, 32, (T.int32(7),), stream=stream, dynamic_smem_bytes=shared)

    lowered = _lower_host(sites, {"a": b"first", "unused": b"other"})
    c = tvm_tirx.codegen.build_module(lowered, tvm_tirx.target.Target("c")).inspect_source()
    assert c.count("static void* __tvm_static_handle") == 1
    assert c.count("cuLibraryLoadData(") == 1
    assert c.count("cuLaunchKernelEx(") == 2
    assert c.count("cuFuncGetAttribute(") == 1
    assert c.count("cuFuncSetAttribute(") == 1
    assert "TVMFFIEnvGetStream" not in c


def test_cubin_symbol_resolution():
    @T.function
    def sequence():
        T.cuda.launch("a.run", 1, 1)
        T.cuda.launch("b.run", 1, 1)
        T.cuda.launch("a.run", 1, 1)

    lowered = _lower_host(sequence, {"a": b"first", "b": b"second", "unused": b"third"})
    constants = []
    tvm_ffi.structural_walk(lowered, (tvm_tirx.ir.GenericConst, constants.append))
    assert sorted(c.value for c in constants) == [b"first", b"second"]
    c = tvm_tirx.codegen.build_module(lowered, tvm_tirx.target.Target("c")).inspect_source()
    assert c.count("static void* __tvm_static_handle") == 2
    assert c.count("cuLibraryLoadData(") == c.count("cuLibraryUnload(") == 2
    assert c.count("cuLibraryGetKernel(") == 3
    assert '"a.run"' not in c and '"b.run"' not in c


@pytest.mark.skipif(not tvm_tirx.runtime.enabled("llvm"), reason="requires LLVM codegen")
@pytest.mark.parametrize("named", [False, True])
def test_same_lowered_host_ir_for_c_and_llvm(named):
    image = b"\x00\xfftest\x00"
    shared = _lower_host(_wrapper(), {"one": image} if named else image)
    assert "call_ffi_kernel" not in shared.script()

    # Feed the very same IRModule to both ordinary code generators.
    c = tvm_tirx.codegen.build_module(shared, tvm_tirx.target.Target("c")).inspect_source()
    llvm = tvm_tirx.codegen.build_module(shared, tvm_tirx.target.Target("llvm")).inspect_source(
        "ll"
    )
    assert c.count("#include <cuda.h>") == 1
    assert c.count("static void* __tvm_static_handle") == 1
    # A zero divisor may appear to work on hardware that does not trap.
    assert c.index("Invalid CUDA launch dimension") < c.index("% threads")
    suffix = "_one" if named else ""
    assert f"static int32_t __tirx_load_library{suffix}(" in c
    assert "__attribute__((destructor))" in c
    assert "@llvm.global_dtors" in llvm
    assert "cuFuncGetAttribute" not in shared.script()
    assert "cuFuncSetAttribute" not in shared.script()
    assert "cuLibraryLoadData" in shared.script() and "cuLibraryUnload" in shared.script()
    for symbol in (
        "cuLibraryLoadData",
        "cuLibraryUnload",
        "TVMFFIHandleInitOnce",
        "cudaSetDevice",
        "cudaGetDevice",
        "cuLibraryGetKernel",
        "cuKernelGetFunction",
        "TVMFFIEnvGetStream",
        "cuLaunchKernelEx",
        "cuGetErrorString",
    ):
        assert f"{symbol}(" in c
        assert re.search(rf"call .*@{symbol}\(", llvm)
    for old in (
        "tirx_cuda_prepare_launch",
        "tirx_cuda_set_device",
        "TVMFFIEnvModLookupFromImports",
    ):
        assert old not in c and old not in llvm


def test_cuda_host_call_builders():
    """A builder emits a single checked statement, even when its output is reused."""
    from tvm_tirx.backend.cuda.transform import LowerCUDAHostLaunch

    @T.function
    def calls():
        T.cuda.driver("cuInit", 0)
        device = T.cuda.runtime("cudaGetDevice", out="int32")
        T.cuda.runtime("cudaSetDevice", device)
        ctx = T.cuda.driver("cuDevicePrimaryCtxRetain", device, out="handle")
        T.cuda.driver("cuCtxSetCurrent", ctx)
        T.cuda.driver("cuDevicePrimaryCtxRelease", device)

    lowered = LowerCUDAHostLaunch()(tvm_tirx.IRModule.from_expr(calls))
    assert tvm_tirx.tirx.analysis.check_well_formed(lowered)
    text = lowered.script()
    assert text.count('"cudaGetDevice"') == text.count('"cuDevicePrimaryCtxRetain"') == 1
    assert text.count("TVMFFIErrorSetRaisedFromCStrParts") == 6
    assert "cuda_check" not in text and "cuLibraryLoadData" not in text
    assert "static_handle" not in text and "cuLibraryUnload" not in text

    with pytest.raises(ValueError, match="CUDA output"):
        T.cuda.driver("cuDeviceGet", 0, out="float64")


def test_checked_lowering_preserves_packed_calls():
    from tvm_tirx.backend.cuda.transform import LowerCUDAHostLaunch

    @T.function
    def calls():
        T.cuda.driver("cuInit", 0)
        T.call_ffi_kernel("legacy", 7, launch_params=[], ty="void")
        T.call_ffi_kernel("configured", 7, launch=T.cuda.LaunchConfig(grid=1, block=32), ty="void")

    mod = tvm_tirx.IRModule.from_expr(calls.with_attr("target", tvm_tirx.target.Target("c")))
    checked = LowerCUDAHostLaunch()(mod).script()
    assert checked.count("call_ffi_kernel") == 2
    assert "cuda_check" not in checked and "cuLaunchKernelEx" not in checked
    direct = LowerCUDAHostLaunch(b"image")(mod).script()
    assert direct.count("call_ffi_kernel") == 1
    assert '"legacy"' in direct and "cuLaunchKernelEx" in direct


def test_checked_cuda_calls():
    """Only explicitly checked statements receive a CUDA error branch."""
    from tvm_tirx.backend.cuda.transform import LowerCUDAHostLaunch

    @T.function
    def calls(device: T.handle):
        T.evaluate(T.cuda.runtime_call("cudaGetDevice", device))
        T.evaluate(T.cuda.driver_call("cuDeviceGet", device, 0))
        T.evaluate(T.call_extern("other_api", device, ty="int32"))

    mod = tvm_tirx.IRModule.from_expr(calls)
    lowered = LowerCUDAHostLaunch(b"")(mod)
    text = lowered.script()
    assert text.count("TVMFFIErrorSetRaisedFromCStrParts") == 2
    assert "cudaGetErrorString" in text and "cuGetErrorString" in text
    assert "other_api" in text and "cuda_check" not in text
    assert "cuLibraryLoadData" not in text and "cuLibraryUnload" not in text

    @T.function
    def bad_use(device: T.handle) -> T.int32:
        return T.cuda.runtime_call("cudaGetDevice", device)

    @T.function
    def nested_call():
        T.evaluate(T.cuda.runtime_call("cudaSetDevice", T.cuda.driver_call("cuInit", 0)))

    for invalid in (bad_use, nested_call):
        with pytest.raises(ValueError, match="must be used as a statement"):
            LowerCUDAHostLaunch(b"")(tvm_tirx.IRModule.from_expr(invalid))


def test_standalone_selection():
    from tvm_tirx.backend.cuda.host_object import _requires_cuda_host

    mod = tvm_tirx.IRModule()
    assert mod.get_attr("cuda.standalone") is None
    assert not _requires_cuda_host(mod)
    for flag in (False, True):
        marked = mod.with_attr("cuda.standalone", flag)
        assert marked.get_attr("cuda.standalone") is flag
        assert _requires_cuda_host(marked) is flag
    with pytest.raises(TypeError, match="boolean"):
        _requires_cuda_host(mod.with_attr("cuda.standalone", "false"))


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_generated_standalone(host, tmp_path):
    n = T.dynamic("n", dtype="int32")

    @T.function
    def scale(x: T.Tensor((n,), T.float32)):
        with T.device_entry(launch=T.cuda.LaunchConfig(grid=T.ceildiv(n, 32), block=32)):
            i = T.cuda.block_idx("x") * 32 + T.cuda.thread_idx("x")
            if i < n:
                x[i] = x[i] * T.float32(2)

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    mod = tvm_tirx.IRModule.from_expr(scale)
    enabled = mod.with_attr("cuda.standalone", True)
    ex = tvm_tirx.compile(enabled, target=target)
    assert not ex.mod.imports
    assert enabled.attrs["cuda.standalone"] and "cuda.standalone" not in mod.attrs
    so = tmp_path / "scale.so"
    ex.export_library(so)
    lib = tvm_ffi.load_module(so, keep_module_alive=False)
    values = np.arange(513, dtype="float32")
    x = tvm_tirx.runtime.tensor(values, tvm_tirx.cuda(0))
    lib["scale"](x)
    np.testing.assert_array_equal(x.numpy(), values * 2)
    if host == "llvm":
        assert tvm_tirx.compile(mod, target=target).mod.imports


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_standalone_workspace(host, cubin, tmp_path):
    n = T.dynamic("n", dtype="int32")

    @T.function
    def pipeline(x: T.Tensor((n,), T.float32), y: T.Tensor((n,), T.float32), t: T.int32) -> T.int32:
        tmp = T.alloc_tensor(ty_args=[T.Tensor((n,), T.float32)])
        T.cuda.launch("add_one", T.ceildiv(n, 64), 64, (x, tmp, n))
        if t == -1:
            return T.int32(1)
        if t == -2:
            T.cuda.driver("cuDeviceGet", -1, out="int32")
        T.cuda.launch("add_one", T.ceildiv(n, t), t, (tmp, y, n))
        return T.int32(0)

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    mod = tvm_tirx.IRModule.from_expr(pipeline).with_attr("cuda.cubin", cubin)
    ex = tvm_tirx.compile(mod, target=target)
    obj = tmp_path / "pipeline.o"
    ex.mod.write_to_file(str(obj))
    data = obj.read_bytes()
    assert b"cudaMallocAsync" in data and b"cudaFreeAsync" in data
    assert b"TVMBackendAllocWorkspace" not in data
    assert b"TVMFFIErrorSetRaisedFromCStrParts." not in data
    values = np.arange(513, dtype="float32")
    dev = tvm_tirx.cuda(0)
    x = tvm_tirx.runtime.tensor(values, dev)
    y = tvm_tirx.runtime.empty(values.shape, "float32", dev)
    fn = ex["pipeline"]
    assert fn(x, y, -1) == 1
    with pytest.raises(RuntimeError, match="cuDeviceGet"):
        fn(x, y, -2)
    with pytest.raises(ValueError, match=r"block\.x"):
        fn(x, y, 0)
    assert fn(x, y, 32) == 0
    np.testing.assert_array_equal(y.numpy(), values + 2)


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_generated_workspace(host):
    @T.function
    def pipeline(x: T.Tensor((32,), T.float32), s: T.handle):
        tmp = T.alloc_tensor(ty_args=[T.Tensor((32,), T.float32)])
        with T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32, stream=s)):
            i = T.cuda.thread_idx("x")
            tmp[i] = x[i] + T.float32(1)
        with T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32, stream=s)):
            j = T.cuda.thread_idx("x")
            x[j] = tmp[j] * T.float32(2)

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    mod = tvm_tirx.IRModule.from_expr(pipeline).with_attr("cuda.standalone", True)
    ex = tvm_tirx.compile(mod, target=target)
    values = np.arange(32, dtype="float32")
    dev = tvm_tirx.cuda(0)
    x = tvm_tirx.runtime.tensor(values, dev)
    stream = dev.create_raw_stream()
    try:
        ex["pipeline"](x, ctypes.c_void_p(stream))
        dev.sync(stream)
        np.testing.assert_array_equal(x.numpy(), (values + 1) * 2)
    finally:
        dev.free_raw_stream(stream)


@pytest.fixture(scope="module")
def cubin():
    from tvm_tirx.backend.cuda.compiler import compile_source

    pytest.importorskip("cuda.bindings.nvrtc")
    return compile_source(
        """
        extern "C" __global__ void add_one(const float* x, float* y, int n) {
          int i = blockIdx.x * blockDim.x + threadIdx.x;
          if (i < n) y[i] = x[i] + 1;
        }

        extern "C" __global__ void write_bits(unsigned short* out, unsigned short x,
                                              unsigned short y) {
          out[0] = x;
          out[1] = y;
        }

        extern "C" __global__ void ping() {}

        extern "C" __global__ void dimensions(int* out) {
          if (blockIdx.x || blockIdx.y || blockIdx.z || threadIdx.x || threadIdx.y || threadIdx.z)
            return;
          out[0] = gridDim.x;
          out[1] = gridDim.y;
          out[2] = gridDim.z;
          out[3] = blockDim.x;
          out[4] = blockDim.y;
          out[5] = blockDim.z;
        }

        extern "C" __global__ void mixed(double* out, signed char a, unsigned short b,
                                         int c, unsigned long long d, float e, double f) {
          extern __shared__ volatile double scratch[];
          if (blockIdx.x || blockIdx.y || blockIdx.z || threadIdx.x || threadIdx.y || threadIdx.z)
            return;
          scratch[7] = a + b + c + (double)d + e + f;
          out[0] = scratch[7];
          out[1] = gridDim.x;
          out[2] = gridDim.y;
          out[3] = gridDim.z;
          out[4] = blockDim.x;
          out[5] = blockDim.y;
          out[6] = blockDim.z;
        }
        """,
        {"cuda": {"compiler": "nvrtc", "target_format": "cubin"}},
        target=tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}),
    ).binary


def _load_object(obj):
    from tvm_tirx.support.nvcc import find_cuda_path

    orc = pytest.importorskip("tvm_ffi_orcjit")
    ctypes.CDLL("libcuda.so.1", mode=ctypes.RTLD_GLOBAL)
    ctypes.CDLL(str(Path(find_cuda_path()) / "lib64/libcudart.so"), mode=ctypes.RTLD_GLOBAL)
    return orc.default_session().load_module(obj)


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_compile_cubin(host, cubin, tmp_path, monkeypatch):
    """Use the regular Executable for named calls, JIT, object and shared library export."""
    n = T.dynamic("n", dtype="int32")

    @I.ir_module
    class Program:
        I.module_attrs({"cuda.cubin": cubin})

        @T.function
        def main(x: T.Tensor((n,), T.float32), y: T.Tensor((n,), T.float32)):
            if n > 0:
                T.cuda.launch("add_one", T.ceildiv(n, 64), 64, (x, y, n))

        @T.function
        def other():
            T.cuda.launch("ping", 1, 1)

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setenv("CC", (os.environ.get("CC") or "cc") + " -O2")
    ex = tvm_tirx.compile(Program, target=target)
    assert isinstance(ex, tvm_tirx.codegen.Executable)
    assert Program.get_attr("cuda.cubin") == cubin
    assert not ex.mod.imports
    assert ex.mod.implements_function("main") and ex.mod.implements_function("other")
    obj = tmp_path / "wrapper.o"
    ex.mod.write_to_file(str(obj))
    assert obj.read_bytes().count(cubin) == 1

    dev = tvm_tirx.cuda(0)
    values = np.arange(513, dtype="float32")
    x = tvm_tirx.runtime.tensor(values, dev)
    y = tvm_tirx.runtime.empty(values.shape, "float32", dev)
    ex["other"]()
    ex(x, y)
    dev.sync()
    np.testing.assert_array_equal(y.numpy(), values + 1)
    assert ex.jit() is ex.jit()
    library = tmp_path / "wrapper.so"
    ex.export_library(library)
    # No tensor allocation or existing CUDA context in the fresh process.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, tvm_ffi; tvm_ffi.load_module(sys.argv[1])['other']()",
            str(library),
        ],
        check=True,
    )
    loaded = tvm_ffi.load_module(library, keep_module_alive=False)
    loaded["main"](y, x)
    dev.sync()
    np.testing.assert_array_equal(x.numpy(), values + 2)


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_scoped_stream_execution(host, cubin):
    entry = T.cuda.kernel("ops.add_one", args=("handle", "handle", "int32"))

    @T.function
    def run(x: T.Tensor((32,), T.float32), a: T.handle, b: T.handle, event: T.handle):
        with T.cuda.stream(a):
            T.cuda.launch(entry, 1, 32, (x, x, 32))
            T.cuda.record_event(event)
        with T.cuda.stream(b):
            T.cuda.wait_event(event)
            with T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32)):
                i = T.cuda.thread_idx("x")
                x[i] = x[i] * T.float32(2)

    from cuda.bindings import driver

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    mod = tvm_tirx.IRModule.from_expr(run).with_attr("cuda.cubin", {"ops": cubin})
    ex = tvm_tirx.compile(mod, target=target)
    values = np.arange(32, dtype="float32")
    dev = tvm_tirx.cuda(0)
    x = tvm_tirx.runtime.tensor(values, dev)
    a, b = dev.create_raw_stream(), dev.create_raw_stream()
    try:
        status, event = driver.cuEventCreate(0)
        assert int(status) == 0
        try:
            ex["run"](x, ctypes.c_void_p(a), ctypes.c_void_p(b), ctypes.c_void_p(int(event)))
            dev.sync(b)
            np.testing.assert_array_equal(x.numpy(), (values + 1) * 2)
        finally:
            driver.cuEventDestroy(event)
    finally:
        dev.free_raw_stream(a)
        dev.free_raw_stream(b)


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_checked_calls_without_cubin(host, tmp_path):
    @T.function
    def query(ordinal: T.int32) -> T.int32:
        T.cuda.driver("cuInit", 0)
        device = T.cuda.driver.cuDeviceGet(ordinal)
        T.cuda.runtime.cudaSetDevice(device)
        return T.cuda.runtime.cudaGetDevice()

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    ex = tvm_tirx.compile(query, target=target)
    path = tmp_path / "query.o"
    ex.mod.write_to_file(str(path))
    obj = path.read_bytes()
    for symbol in (
        b"cuLibraryLoadData",
        b"cuLibraryUnload",
        b"cuLaunchKernelEx",
        b"TVMFFIHandleInitOnce",
    ):
        assert symbol not in obj
    mod = _load_object(obj)
    with pytest.raises(RuntimeError, match="cuDeviceGet"):
        mod["query"](-1)
    assert mod["query"](0) == 0
    with pytest.raises(RuntimeError, match="cuDeviceGet"):
        ex["query"](-1)
    assert ex["query"](0) == 0


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_mixed_same_name(host, cubin):
    """The private device function keeps its symbol even when the cubin exports it."""

    @I.ir_module
    class Program:
        @T.function
        def main(x: T.Tensor((32,), T.float32), y: T.Tensor((32,), T.float32)):
            T.cuda.launch("add_one", 1, 32, (x, x, 32))
            Program.add_one(x.data, y.data, 32)

        @T.function(private=True)
        def add_one(a: T.handle("float32"), b: T.handle("float32"), n: T.int32):
            T.func_attr({"target": T.target("cuda")})
            x = T.decl_tensor(a, ty_args=[T.Tensor((32,), T.float32, data=a)])
            y = T.decl_tensor(b, ty_args=[T.Tensor((32,), T.float32, data=b)])
            with T.launch_thread("threadIdx.x", 32) as i:
                if i < n:
                    y[i] = x[i] * T.float32(2)

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    ex = tvm_tirx.compile(Program.with_attr("cuda.cubin", cubin), target=target)
    values = np.arange(32, dtype="float32")
    dev = tvm_tirx.cuda(0)
    x = tvm_tirx.runtime.tensor(values, dev)
    y = tvm_tirx.runtime.empty((32,), "float32", dev)
    ex["main"](x, y)
    np.testing.assert_array_equal(y.numpy(), (values + 1) * 2)
    with pytest.raises(ValueError, match="Ambiguous CUDA kernel"):
        tvm_tirx.compile(Program.with_attr("cuda.cubin", {"a": cubin, "b": cubin}), target=target)


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_mixed_legacy_zero_extent(host, cubin):
    @T.function
    def legacy(x: T.Tensor((1,), T.float32), blocks: T.int32, threads: T.int32):
        T.cuda.launch("add_one", 1, 1, (x, x, 1))
        with T.launch_thread("blockIdx.x", blocks) as bx:
            with T.launch_thread("threadIdx.x", threads) as tx:
                x[bx + tx] = x[bx + tx] * T.float32(2)

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    mod = tvm_tirx.IRModule.from_expr(legacy).with_attr("cuda.cubin", cubin)
    ex = tvm_tirx.compile(mod, target=target)
    x = tvm_tirx.runtime.tensor(np.zeros(1, dtype="float32"), tvm_tirx.cuda(0))
    ex["legacy"](x, 0, 0)
    np.testing.assert_array_equal(x.numpy(), [2])


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_mixed_launch_thread(host, cubin, tmp_path):
    """A generated kernel must not make the sole user image ambiguous."""
    n = T.dynamic("n", dtype="int32")

    @T.function
    def pipeline(x: T.Tensor((n,), T.float32), y: T.Tensor((n,), T.float32), factor: T.float32):
        T.cuda.launch("add_one", T.ceildiv(n, 64), 64, (x, y, n))
        with T.launch_thread("blockIdx.x", T.ceildiv(n, 32)) as bx:
            with T.launch_thread("threadIdx.x", 32) as tx:
                i = bx * 32 + tx
                if i < n:
                    y[i] = y[i] * factor
        T.cuda.launch("add_one", T.ceildiv(n, 64), 64, (y, y, n))

    program = tvm_tirx.IRModule.from_expr(pipeline).with_attr("cuda.cubin", cubin)
    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    ex = tvm_tirx.compile(program, target=target)
    assert not ex.mod.imports and program.get_attr("cuda.cubin") == cubin
    obj = tmp_path / "mixed.o"
    ex.mod.write_to_file(str(obj))
    assert obj.read_bytes().count(cubin) == 1
    lib = tmp_path / "mixed.so"
    ex.export_library(lib)
    loaded = tvm_ffi.load_module(lib, keep_module_alive=False)
    for length, fn in ((31, ex["pipeline"]), (513, loaded["pipeline"])):
        values = np.arange(length, dtype="float32")
        x = tvm_tirx.runtime.tensor(values, tvm_tirx.cuda(0))
        y = tvm_tirx.runtime.empty((length,), "float32", tvm_tirx.cuda(0))
        fn(x, y, 3.0)
        np.testing.assert_array_equal(y.numpy(), (values + 1) * 3 + 1)


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_mixed_device_entries(host, cubin, monkeypatch):
    """Use explicit streams, dynamic shared memory and distinct device groups."""
    from tvm_tirx.backend.cuda import compiler

    n = T.dynamic("n", dtype="int32")

    @T.function
    def run(x: T.Tensor((n,), T.float32), stream: T.handle, shared: T.int32):
        T.cuda.launch("ops.add_one", T.ceildiv(n, 32), 32, (x, x, n), stream=stream)
        with T.device_entry(
            launch=T.cuda.LaunchConfig(
                grid=T.ceildiv(n, 32), block=32, stream=stream, dynamic_smem_bytes=shared
            ),
            kernel_attrs=T.cuda.KernelAttributes(min_blocks_per_sm=1),
        ):
            buf = T.alloc_tensor(ty_args=[T.Tensor((32,), T.float32, scope="shared.dyn")])
            tx = T.cuda.thread_idx("x")
            i = T.cuda.block_idx("x") * 32 + tx
            if i < n:
                buf[tx] = x[i] * T.float32(2)
                x[i] = buf[tx]
        with T.device_entry(
            launch=T.cuda.LaunchConfig(grid=T.ceildiv(n, 64), block=64, stream=stream),
            kernel_attrs=T.cuda.KernelAttributes(max_registers_per_thread=92),
            backend_config={"cuda": {"nvrtc": ["--ftz=false"]}},
        ):
            j = T.cuda.block_idx("x") * 64 + T.cuda.thread_idx("x")
            if j < n:
                x[j] = x[j] - T.float32(3)

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    mod = tvm_tirx.IRModule.from_expr(run).with_attr("cuda.cubin", {"ops": cubin})
    compile_source = compiler.compile_source
    binaries = []

    def record(*args, **kwargs):
        result = compile_source(*args, **kwargs)
        binaries.append(result.binary)
        return result

    monkeypatch.setattr(compiler, "compile_source", record)
    ex = tvm_tirx.compile(mod, target=target)
    assert not ex.mod.imports and len(binaries) == 2
    values = np.arange(513, dtype="float32")
    dev = tvm_tirx.cuda(0)
    x = tvm_tirx.runtime.tensor(values, dev)
    stream = dev.create_raw_stream()
    try:
        ex["run"](x, ctypes.c_void_p(stream), 128)
        dev.sync(stream)
        np.testing.assert_array_equal(x.numpy(), (values + 1) * 2 - 3)
    finally:
        dev.free_raw_stream(stream)


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_named_cubins(host, cubin, tmp_path):
    """Select two different implementations of the same entry in one host function."""
    from tvm_tirx.backend.cuda.compiler import compile_source

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)

    def make_image(op):
        return compile_source(
            'extern "C" __global__ void run(int* x) { x[threadIdx.x] ' + op + "; }",
            {"cuda": {"compiler": "nvrtc", "target_format": "cubin"}},
            target=target,
        ).binary

    inc, scale = make_image("+= 1"), make_image("*= 2")

    @I.ir_module
    class Program:
        I.module_attrs({"cuda.cubin": {"inc": inc, "scale": scale, "unused": cubin}})

        @T.function
        def main(x: T.Tensor((32,), T.int32)):
            T.cuda.launch("inc.run", 1, 32, (x,))
            T.cuda.launch("scale.run", 1, 32, (x,))

        @T.function
        def increment(x: T.Tensor((32,), T.int32)):
            T.cuda.launch("inc.run", 1, 32, (x.data,))

    ex = tvm_tirx.compile(Program, target=target)
    assert not ex.mod.imports
    obj = tmp_path / "named.o"
    ex.mod.write_to_file(str(obj))
    data = obj.read_bytes()
    assert data.count(inc) == data.count(scale) == 1
    assert cubin not in data
    assert Program.get_attr("cuda.cubin")["unused"] == cubin

    dev = tvm_tirx.cuda(0)
    values = np.arange(32, dtype="int32")
    x = tvm_tirx.runtime.tensor(values, dev)
    ex["increment"](x)
    ex["main"](x)
    dev.sync()
    np.testing.assert_array_equal(x.numpy(), (values + 2) * 2)
    library = tmp_path / "named.so"
    ex.export_library(library)
    loaded = tvm_ffi.load_module(library, keep_module_alive=False)
    loaded["main"](x)
    dev.sync()
    np.testing.assert_array_equal(x.numpy(), ((values + 2) * 2 + 1) * 2)


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host_kind", ["c", "llvm", "cuda_host"])
def test_standalone_raw_cubin(host_kind, cubin, tmp_path, monkeypatch):
    """A native TVM-FFI process can run a single deployed library."""
    from tvm_ffi import cpp, libinfo

    from tvm_tirx.support.nvcc import find_cuda_path

    n = T.dynamic("n")

    @T.function
    def wrapper(x: T.Tensor((n,), T.float32), y: T.Tensor((n,), T.float32), threads: T.int32):
        # Two sites with different launch fields for the same cubin entry.
        if n <= threads:
            T.cuda.launch("add_one", 1, threads, (x.data, y.data, T.Cast("int32", n)))
        else:
            T.cuda.launch(
                "add_one",
                T.ceildiv(n, threads),
                threads,
                (x, y, T.Cast("int32", n)),
                dynamic_smem_bytes=128,
            )

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host_kind)
    cuda = Path(find_cuda_path())
    ffi_lib = Path(libinfo.find_libtvm_ffi()).parent
    cxx = shlex.split(os.environ.get("CXX") or "c++")
    library = tmp_path / "wrapper.so"
    if host_kind in ("c", "llvm"):
        # A raw image needs neither a device compiler nor a C++ support build.
        def unexpected(*args, **kwargs):
            pytest.fail("Unexpected device compiler or C++ support build")

        monkeypatch.setattr(cpp, "build", unexpected)
        monkeypatch.setattr(tvm_tirx.support.nvcc, "_compile_cuda_nvrtc", unexpected)
        monkeypatch.setattr(tvm_tirx.support.nvcc, "_compile_cuda_nvcc", unexpected)
        program = tvm_tirx.IRModule.from_expr(wrapper).with_attr("cuda.cubin", cubin)
        ex = tvm_tirx.compile(program, target=target)
        assert ex.mod.implements_function("wrapper") and ex.mod.implements_function("main")
        path = tmp_path / "wrapper.o"
        ex.mod.write_to_file(str(path))
        obj = path.read_bytes()
        assert obj.count(cubin) == 1
        # ORC's ELF platform only schedules finalization for modules with an init entry.
        sections = subprocess.check_output(["readelf", "-SW", path], text=True)
        assert ".init_array" in sections and ".fini_array" in sections
        # Find the relocation in the compiled wrapper (the compute block may be outlined).
        disasm = subprocess.check_output(["objdump", "-dr", path], text=True)
        blocks = re.split(r"(?m)^[0-9a-f]+ <([^>]+)>:$", disasm)
        assert any(
            "wrapper" in name and re.search(r"\bR_\S+\s+cuLaunchKernelEx\b", body)
            for name, body in zip(blocks[1::2], blocks[2::2], strict=True)
        )
        relocs = subprocess.check_output(["readelf", "-Wr", path], text=True)
        assert "TVMBackend" not in relocs and "TVMFFIEnvModLookupFromImports" not in relocs
        assert "tirx_cuda_prepare_launch" not in relocs and "tirx_cuda_set_device" not in relocs
        assert "cuFuncSetAttribute" in relocs and "cuDeviceGetAttribute" in relocs
        assert "TVMFFIHandleInitOnce" in relocs and "tirx_cuda_library" not in relocs
        assert "cuLibraryLoadData" in relocs and "cuLibraryUnload" in relocs
        ex.export_library(library, options=["-Wl,-z,defs"])
        run = _load_object(obj)["wrapper"]
        dev = tvm_tirx.cuda(0)
        stream = dev.create_raw_stream()
        try:
            values = np.arange(513, dtype="float32")
            x = tvm_tirx.runtime.tensor(values, dev)
            y = tvm_tirx.runtime.empty(values.shape, "float32", dev)
            with tvm_ffi.use_raw_stream(dev, stream):
                for invalid in (0, 2048):
                    with pytest.raises(ValueError, match=r"add_one.*block\.x"):
                        run(x, y, invalid)
                run(x, y, 64)
                dev.sync(stream)
            np.testing.assert_array_equal(y.numpy(), values + 1)
        finally:
            dev.free_raw_stream(stream)
    else:
        host = tvm_tirx.compile(wrapper, target=target).mod
        assert not host.imports
        shutil.copyfile(build_cuda_host(host, cubin=cubin), library)
        assert jit_cuda_host(host, cubin=cubin)["wrapper"] is not None

    runner = tmp_path / "runner"
    subprocess.run(
        [
            *cxx,
            "-std=c++17",
            Path(__file__).with_name("standalone_cubin_runner.cc"),
            *[f"-I{inc}" for inc in libinfo.include_paths()],
            f"-I{cuda / 'include'}",
            f"-L{cuda / 'lib64'}",
            "-lcudart",
            f"-L{ffi_lib}",
            f"-Wl,-rpath,{ffi_lib}",
            "-ltvm_ffi",
            "-o",
            runner,
        ],
        check=True,
    )
    subprocess.run([runner, library], cwd=tmp_path, check=True)


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_standalone_mixed_launch_sites(host, cubin, tmp_path):
    @T.function
    def mixed_args(
        out: T.Tensor((7,), T.float64), value: T.int32, stream: T.handle, shared: T.int32
    ):
        T.cuda.launch("ping", 1, 1)
        T.cuda.launch(
            "mixed",
            (2, 3, 4),
            (5, 6, 2),
            (
                out.data,
                T.int8(-7),
                T.uint16(65533),
                value,
                T.uint64(4294967297),
                T.float32(1.25),
                T.float64(0.125),
            ),
            stream=stream,
            dynamic_smem_bytes=shared,
        )

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    program = tvm_tirx.IRModule.from_expr(mixed_args).with_attr("cuda.cubin", cubin)
    ex = tvm_tirx.compile(program, target=target)
    path = tmp_path / "mixed.o"
    ex.mod.write_to_file(str(path))
    assert path.read_bytes().count(cubin) == 1
    run = ex["mixed_args"]
    dev = tvm_tirx.cuda(0)
    out = tvm_tirx.runtime.empty((7,), "float64", dev)
    stream = dev.create_raw_stream()
    try:
        with tvm_ffi.use_raw_stream(dev, stream):
            run(out, -42, ctypes.c_void_p(stream), 64)
            dev.sync(stream)
        expected = -7 + 65533 - 42 + 4294967297 + 1.25 + 0.125
        np.testing.assert_array_equal(out.numpy(), [expected, 2, 3, 4, 5, 6, 2])
    finally:
        dev.free_raw_stream(stream)


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_standalone_16bit_scalar_arguments(host, cubin):
    @T.function
    def scalar_bits(out: T.Tensor((2,), T.uint16), value: T.float32):
        T.cuda.launch(
            "write_bits",
            1,
            1,
            (out.data, T.Cast("float16", value), T.Cast("bfloat16", value)),
        )

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    program = tvm_tirx.IRModule.from_expr(scalar_bits).with_attr("cuda.cubin", cubin)
    ex = tvm_tirx.compile(program, target=target)
    run = ex["scalar_bits"]
    out = tvm_tirx.runtime.empty((2,), "uint16", tvm_tirx.cuda(0))
    run(out, 1.5)
    np.testing.assert_array_equal(out.numpy(), [0x3E00, 0x3FC0])


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_dynamic_tuple_launch(host, cubin):
    """Read all six dimensions on the GPU and reuse the wrapper after invalid input."""

    @T.function
    def report(out: T.Tensor((6,), T.int32), n: T.int32, threads: T.int32):
        T.cuda.launch("dimensions", (T.ceildiv(n, threads), 3, 2), (threads, 2), (out.data,))

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    program = tvm_tirx.IRModule.from_expr(report).with_attr("cuda.cubin", cubin)
    ex = tvm_tirx.compile(program, target=target)
    assert ex.mod.implements_function("main") and ex.jit().implements_function("main")
    run = ex["main"]
    out = tvm_tirx.runtime.empty((6,), "int32", tvm_tirx.cuda(0))
    with pytest.raises(ValueError, match="Invalid CUDA launch dimension"):
        run(out, 513, 0)
    with pytest.raises(ValueError, match="at most 1024 threads"):
        run(out, 513, 513)
    for threads, grid in ((32, 17), (64, 9), (128, 5)):
        run(out, 513, threads)
        np.testing.assert_array_equal(out.numpy(), [grid, 3, 2, threads, 2, 1])


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_direct_launch_configuration(host, cubin):
    """Exercise dynamic ranges, explicit streams and recovery on the same image."""

    @T.function
    def configured(
        x: T.Tensor((1,), T.float32),
        y: T.Tensor((1,), T.float32),
        grid: T.int64,
        width: T.int64,
        depth: T.int64,
        shared: T.int64,
        stream: T.handle,
    ):
        T.cuda.launch(
            "add_one", grid, (width, 1, depth), (x, y, 1), dynamic_smem_bytes=shared, stream=stream
        )

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    program = tvm_tirx.IRModule.from_expr(configured).with_attr("cuda.cubin", cubin)
    ex = tvm_tirx.compile(program, target=target)
    run = ex["configured"]
    dev = tvm_tirx.cuda(0)
    x = tvm_tirx.runtime.tensor(np.array([41], dtype="float32"), dev)
    y = tvm_tirx.runtime.empty((1,), "float32", dev)
    stream = dev.create_raw_stream()
    handle = ctypes.c_void_p(stream)
    try:
        for grid in (0, 2**32):
            with pytest.raises(
                ValueError, match=r"Invalid CUDA launch dimension.*add_one.*grid\.x"
            ):
                run(x, y, grid, 1, 1, 0, handle)
        for depth in (0, 2**32 - 1):
            with pytest.raises(ValueError, match=r"add_one.*block\.z"):
                run(x, y, 1, 1, depth, 0, handle)
        with pytest.raises(ValueError, match="add_one block must contain at most 1024"):
            run(x, y, 1, 33, 32, 0, handle)
        for shared in (-1, 2**32):
            with pytest.raises(
                ValueError, match=r"Invalid shared memory size.*add_one.*dynamic_smem_bytes"
            ):
                run(x, y, 1, 1, 1, shared, handle)
        with pytest.raises(ValueError, match="exceeds the CUDA device limit"):
            run(x, y, 1, 1, 1, 2**30, handle)
        # A valid thread count can still exceed the device limit on block.z.
        with pytest.raises(RuntimeError, match=r"cuLaunchKernelEx: .*invalid"):
            run(x, y, 1, 1, 128, 0, handle)
        run(x, y, 1, 1, 1, 128, handle)
        dev.sync(stream)
        np.testing.assert_array_equal(y.numpy(), [42])
    finally:
        dev.free_raw_stream(stream)


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_checked_cuda_call_recovery(host, cubin):
    """Exercise Driver and Runtime errors before a valid launch on the same object."""

    @T.function
    def checked(
        x: T.Tensor((1,), T.float32), y: T.Tensor((1,), T.float32), ordinal: T.int32, mode: T.int32
    ):
        if mode == 0:
            T.evaluate(T.cuda.runtime_call("cudaSetDevice", ordinal))
        else:
            device = T.cuda.driver("cuDeviceGet", ordinal, out="int32")
            T.cuda.runtime("cudaSetDevice", device)
        T.cuda.launch("add_one", 1, 1, (x.data, y.data, 1))

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    program = tvm_tirx.IRModule.from_expr(checked).with_attr("cuda.cubin", cubin)
    ex = tvm_tirx.compile(program, target=target)
    run = ex["checked"]
    dev = tvm_tirx.cuda(0)
    x = tvm_tirx.runtime.tensor(np.array([19], dtype="float32"), dev)
    y = tvm_tirx.runtime.empty((1,), "float32", dev)
    for mode, api in enumerate(("cudaSetDevice", "cuDeviceGet")):
        with pytest.raises(RuntimeError, match=api + ": "):
            run(x, y, -1, mode)
        run(x, y, 0, mode)
        dev.sync()
        np.testing.assert_array_equal(y.numpy(), [20])


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_standalone_dispatch(host, tmp_path):
    """Export the inferred entry and run the selected workspace pipeline after reload."""

    @T.jit
    def pipeline(x: T.Tensor((N,), DT), *, N: T.constexpr, DT: T.constexpr):  # noqa: F821
        tmp = T.alloc_tensor(ty_args=[T.Tensor((N,), DT)])
        with T.device_entry(launch=T.cuda.LaunchConfig(grid=N // 32, block=32)):
            i = T.cuda.block_idx("x") * 32 + T.cuda.thread_idx("x")
            tmp[i] = x[i] + T.Cast(DT, 1)
        with T.device_entry(launch=T.cuda.LaunchConfig(grid=N // 32, block=32)):
            j = T.cuda.block_idx("x") * 32 + T.cuda.thread_idx("x")
            x[j] = tmp[j] * T.Cast(DT, 2)

    entry = pipeline.dispatch(DT=[T.float32, T.int32], N=[32, 64])
    mod = tvm_tirx.IRModule.from_expr(entry).with_attr("cuda.standalone", True)
    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    exe = tvm_tirx.compile(mod, target=target)
    assert not exe.mod.imports
    path = tmp_path / "pipeline.so"
    exe.export_library(path)
    lib = tvm_ffi.load_module(path, keep_module_alive=False)
    dev = tvm_tirx.cuda(0)
    run = lib["pipeline"]
    for dtype in ("float32", "int32"):
        with pytest.raises(ValueError, match="Unsupported dispatch"):
            run(tvm_tirx.runtime.empty((48,), dtype, dev))
        for n in (32, 64):
            values = np.arange(n, dtype=dtype)
            x = tvm_tirx.runtime.tensor(values, dev)
            run(x)
            np.testing.assert_array_equal(x.numpy(), (values + 1) * 2)


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_dispatch_shared_workspace(host):
    """One temporary and one pair of kernels serve both launch geometries."""

    @T.function
    def select(x: T.Tensor((96,), T.int32), blocks: T.int32, stream: T.handle):
        tmp = T.alloc_tensor(ty_args=[T.Tensor((96,), T.int32)])
        with T.cuda.stream(stream):
            with T.dispatch(blocks, [2, 3]) as grid:
                with T.device_entry(launch=T.cuda.LaunchConfig(grid=grid, block=32)):
                    i = T.cuda.block_idx("x") * 32 + T.cuda.thread_idx("x")
                    tmp[i] = x[i] + 1
                with T.device_entry(launch=T.cuda.LaunchConfig(grid=grid, block=32)):
                    j = T.cuda.block_idx("x") * 32 + T.cuda.thread_idx("x")
                    x[j] = tmp[j] * 2

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    mod = tvm_tirx.IRModule.from_expr(select).with_attr("cuda.standalone", True)
    tr = tvm_tirx.tirx.transform
    split = tvm_tirx.ir.transform.Sequential(
        [tr.BindTarget(target), tr.TileDispatch(), tr.LowerTensorLayouts(), tr.SplitHostDevice()]
    )(mod)
    assert sum(f.attrs.get("calling_conv") == 2 for f in split.functions.values()) == 2
    run = tvm_tirx.compile(mod, target=target)["select"]
    dev = tvm_tirx.cuda(0)
    stream = dev.create_raw_stream()
    try:
        values = np.arange(96, dtype="int32")
        x = tvm_tirx.runtime.tensor(values, dev)
        with pytest.raises(ValueError, match="Unsupported dispatch"):
            run(x, 4, ctypes.c_void_p(stream))
        for grid in [2, 3]:
            run(x, grid, ctypes.c_void_p(stream))
            dev.sync(stream)
            values[: grid * 32] = (values[: grid * 32] + 1) * 2
            np.testing.assert_array_equal(x.numpy(), values)
    finally:
        dev.free_raw_stream(stream)


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_mixed_dispatch(host, cubin):
    """Call one cached specialization on two streams with a caller-owned event."""
    from cuda.bindings import driver

    add = T.cuda.kernel("ops.add_one", args=("handle", "handle", "int32"))

    @T.jit
    def update(x: T.Tensor((32,), T.float32), stream: T.handle, *, scale: T.constexpr):
        tmp = T.alloc_tensor(ty_args=[T.Tensor((32,), T.float32)])
        # Both launches must use the same stream, even after parameter binding.
        T.cuda.launch(add, 1, 32, (x, tmp, 32), stream=stream)
        with T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32)):
            i = T.cuda.thread_idx("x")
            x[i] = tmp[i] * T.float32(scale)

    update.specialize(scale=2)

    @T.function
    def run(x: T.TensorView, a: T.handle, b: T.handle, ready: T.handle, factor: T.int32):
        with T.cuda.stream(a):
            with T.dispatch(factor, [2, 3]) as scale:
                update(x, a, scale=scale)
            T.cuda.record_event(ready)
        with T.cuda.stream(b):
            T.cuda.wait_event(ready)
            update(x, b, scale=2)

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    mod = tvm_tirx.IRModule.from_expr(run).with_attr("cuda.cubin", {"ops": cubin})
    exe = tvm_tirx.compile(mod, target=target)
    dev = tvm_tirx.cuda(0)
    values = np.arange(32, dtype="float32")
    x = tvm_tirx.runtime.tensor(values, dev)
    a, b = dev.create_raw_stream(), dev.create_raw_stream()
    try:
        status, event = driver.cuEventCreate(0)
        assert int(status) == 0
        try:
            args = x, ctypes.c_void_p(a), ctypes.c_void_p(b), ctypes.c_void_p(int(event))
            with pytest.raises(ValueError, match="Unsupported dispatch"):
                exe["run"](*args, 4)
            for scale in [2, 3]:
                exe["run"](*args, scale)
                dev.sync(b)
                values = ((values + 1) * scale + 1) * 2
                np.testing.assert_array_equal(x.numpy(), values)
        finally:
            driver.cuEventDestroy(event)
    finally:
        dev.free_raw_stream(a)
        dev.free_raw_stream(b)
