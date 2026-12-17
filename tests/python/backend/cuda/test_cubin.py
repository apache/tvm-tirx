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
from tvm_tirx.backend.cuda import (
    build_cuda_host,
    build_cuda_host_object,
    export_cuda_host,
    jit_cuda_host,
)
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
                (x.data, y.data, T.Cast("int32", n)),
                T.cuda.LaunchConfig(grid=T.ceildiv(n, threads), block=threads),
            )

    return wrapper


def test_launch_shorthand():
    """Inline fields and compact tensor arguments use the existing kernel call IR."""
    n = T.dynamic("n")

    @T.function
    def short(x: T.Tensor((n,), T.float32), stream: T.handle, shared: T.int64):
        T.cuda.launch("ping", grid=1, block=1, stream=T.cuda.default_stream())
        T.cuda.launch(
            "work", (x, n), grid=(n, 2), block=32, stream=stream, dynamic_smem_bytes=shared
        )

    @T.function
    def explicit(x: T.Tensor((n,), T.float32), stream: T.handle, shared: T.int64):
        T.cuda.launch(
            "ping",
            (),
            T.cuda.LaunchConfig(grid=1, block=1, stream=T.reinterpret(T.uint64(0), ty="handle")),
        )
        T.cuda.launch(
            "work",
            (x.data, n),
            T.cuda.LaunchConfig(grid=(n, 2), block=32, stream=stream, dynamic_smem_bytes=shared),
        )

    tvm_tirx.ir.assert_structural_equal(short.body, explicit.body, map_free_vars=True)
    parsed = tvm_tirx.script.from_source(short.script(), extra_vars={"T": T})
    tvm_tirx.ir.assert_structural_equal(short, parsed)


def test_launch_shorthand_diagnostics():
    config = T.cuda.LaunchConfig(grid=1, block=1)
    with pytest.raises(TypeError, match="cannot mix"):
        T.cuda.launch("ping", config=config, grid=2)
    with pytest.raises(TypeError, match="block"):
        T.cuda.launch("ping", grid=1)
    with pytest.raises(ValueError, match=r"ping.*grid.*positive"):
        T.cuda.launch("ping", grid=0, block=1)
    tensor = T.Var("x", T.Tensor((8,), T.float32))
    for arg in (tensor, 1):
        with pytest.raises(TypeError, match="argument sequence"):
            T.cuda.launch("work", arg, config)
    with pytest.raises(TypeError, match=r"work argument 1.*region"):
        T.cuda.launch("work", (tensor[1:3],), config)
    for ty in (
        T.Tensor((8,), T.float32, scope="shared"),
        T.Tensor((8,), T.float32, layout=T.TileLayout(T.S[8] + 1)),
    ):
        with pytest.raises(TypeError, match=r"work argument 2.*compact global tensor"):
            T.cuda.launch("work", (tensor, T.Var("y", ty)), config)


def test_cubin_diagnostics():
    with pytest.raises(ValueError, match="CUDA kernel symbol"):
        T.cuda.launch("not valid", (), T.cuda.LaunchConfig(grid=1, block=1))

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
    with pytest.raises(ValueError, match="add_one requires a cubin"):
        tvm_tirx.compile(wrapper, target=host)
    with pytest.raises(ValueError, match="add_one requires a cubin"):
        build_cuda_host_object(wrapper, target=host)
    for invalid in (b"\x7fELF", bytes(header)):
        with pytest.raises(ValueError, match="CUDA ELF cubin"):
            build_cuda_host_object(wrapper, target=host, cubin=invalid)
    header[18:20] = (190).to_bytes(2, "little")
    image = bytes(header)
    bound = tvm_tirx.IRModule.from_expr(wrapper).with_attr("cuda.cubin", image)
    with pytest.raises(ValueError, match="Supply the cubin once"):
        build_cuda_host_object(bound, cubin=image, target=host)
    with pytest.raises(ValueError, match="CUDA device target"):
        tvm_tirx.compile(bound, target="c")
    with pytest.raises(ValueError, match="C or LLVM"):
        tvm_tirx.compile(bound, target=target)
    with pytest.raises(ValueError, match="CUDA ELF cubin"):
        tvm_tirx.compile(bound.with_attr("cuda.cubin", "file.cubin"), target=host)

    @T.function
    def mixed(x: T.Tensor((32,), T.int32)):
        T.cuda.launch("mixed_kernel", (x.data,), T.cuda.LaunchConfig(grid=1, block=32))
        with T.launch_thread("threadIdx.x", 32) as i:
            x[i] = i

    with pytest.raises(ValueError, match="only host functions"):
        build_cuda_host_object(mixed, target=host, cubin=image)
    bound_mixed = tvm_tirx.IRModule.from_expr(mixed).with_attr("cuda.cubin", image)
    with pytest.raises(ValueError, match="only host functions"):
        tvm_tirx.compile(bound_mixed, target=host)

    @T.function
    def cooperative(x: T.Tensor((1,), T.int32)):
        T.cuda.launch("fill", (x.data,), T.cuda.LaunchConfig(grid=1, block=1, cooperative=True))

    with pytest.raises(ValueError, match=r"Unsupported direct CUDA launch attributes.*cooperative"):
        build_cuda_host_object(cooperative, target=host, cubin=image)


def test_cubin_module_metadata():
    """The image is binary metadata. An ordinary diagnostic should not dump it."""
    image = bytes(range(256)) * 4

    @I.ir_module
    class Program:
        I.module_attrs({"cuda.cubin": image})

        @T.function
        def main():
            T.cuda.launch("ping", grid=1, block=1)

    assert Program.get_attr("cuda.cubin") == image
    assert "Metadata omitted" in Program.script()
    parsed = tvm_tirx.script.from_source(
        Program.script(show_meta=True), extra_vars={"I": I, "T": T}
    )
    tvm_tirx.ir.assert_structural_equal(Program, parsed)
    assert parsed.get_attr("cuda.cubin") == image


def _lower_standalone(wrapper, image=b"\x00\xfftest\x00"):
    from tvm_tirx.backend.cuda.transform import LowerCUDAHostLaunch
    from tvm_tirx.tirx._compile import _split_host_device_modules

    mod = tvm_tirx.IRModule.from_expr(wrapper)
    target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_80"}, host="c")
    pipeline, finalize_host, _ = tvm_tirx.tirx.get_default_tir_pipeline(
        target, mod, target_to_bind=target
    )
    host, devices = _split_host_device_modules(pipeline(mod))
    assert not devices and "call_ffi_kernel" in host.script()
    lowered = LowerCUDAHostLaunch(image)(host)
    assert tvm_tirx.tirx.analysis.check_well_formed(lowered)
    assert "call_ffi_kernel" not in lowered.script()
    assert "cuda_check" not in lowered.script()
    return finalize_host()(lowered)


def test_launch_templates_keep_images_separate():
    """Reusing a template must not share the actual cubin across modules."""
    wrapper = _wrapper()
    images = [b"\x00first\xff", b"\x00other\xfe"]
    modules = [_lower_standalone(wrapper, image) for image in images]
    for mod, image in zip(modules, images, strict=True):
        constants = []
        tvm_ffi.structural_walk(mod, (tvm_tirx.ir.GenericConst, constants.append))
        assert [const.value for const in constants] == [image]


def test_specialize_launch_sites():
    @T.function
    def sites(stream: T.handle, shared: T.int64):
        # An explicit null stream selects the CUDA default even under use_raw_stream.
        T.cuda.launch("ping", grid=1, block=1, stream=T.cuda.default_stream())
        T.cuda.launch(
            "other",
            (T.int32(7),),
            T.cuda.LaunchConfig(grid=2, block=32, stream=stream, dynamic_smem_bytes=shared),
        )

    lowered = _lower_standalone(sites)
    c = tvm_tirx.codegen.build_module(lowered, tvm_tirx.target.Target("c")).inspect_source()
    assert c.count("static void* __tvm_static_handle") == 1
    assert c.count("cuLibraryLoadData(") == 1
    assert c.count("cuLaunchKernelEx(") == 2
    assert c.count("cuFuncGetAttribute(") == 1
    assert c.count("cuFuncSetAttribute(") == 1
    assert "TVMFFIEnvGetStream" not in c


@pytest.mark.skipif(not tvm_tirx.runtime.enabled("llvm"), reason="requires LLVM codegen")
def test_same_lowered_host_ir_for_c_and_llvm():
    shared = _lower_standalone(_wrapper())

    # Feed the very same IRModule to both ordinary code generators.
    c = tvm_tirx.codegen.build_module(shared, tvm_tirx.target.Target("c")).inspect_source()
    llvm = tvm_tirx.codegen.build_module(shared, tvm_tirx.target.Target("llvm")).inspect_source(
        "ll"
    )
    assert c.count("#include <cuda.h>") == 1
    assert c.count("static void* __tvm_static_handle") == 1
    assert "static int32_t __tirx_load_library(" in c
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
def test_compile_cubin(host, cubin, tmp_path):
    """Use the regular Executable for named calls, JIT, object and shared library export."""
    n = T.dynamic("n", dtype="int32")

    @I.ir_module
    class Program:
        I.module_attrs({"cuda.cubin": cubin})

        @T.function
        def main(x: T.Tensor((n,), T.float32), y: T.Tensor((n,), T.float32)):
            if n > 0:
                T.cuda.launch("add_one", (x, y, n), grid=T.ceildiv(n, 64), block=64)

        @T.function
        def other():
            T.cuda.launch("ping", grid=1, block=1)

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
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
    loaded = tvm_ffi.load_module(library, keep_module_alive=False)
    loaded["main"](y, x)
    dev.sync()
    np.testing.assert_array_equal(x.numpy(), values + 2)


@pytest.mark.gpu
@pytest.mark.skipif(sys.platform != "linux" or not env.has_cuda(), reason="requires Linux and CUDA")
@pytest.mark.parametrize("host", ["c", "llvm"])
def test_checked_calls_without_cubin(host):
    @T.function
    def query(ordinal: T.int32) -> T.int32:
        T.cuda.driver("cuInit", 0)
        device = T.cuda.driver("cuDeviceGet", ordinal, out="int32")
        T.cuda.runtime("cudaSetDevice", device)
        return T.cuda.runtime("cudaGetDevice", out="int32")

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    obj = build_cuda_host_object(query, target=target)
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
    ex = tvm_tirx.compile(query, target=target)
    with pytest.raises(RuntimeError, match="cuDeviceGet"):
        ex["query"](-1)
    assert ex["query"](0) == 0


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
            T.cuda.launch(
                "add_one",
                (x.data, y.data, T.Cast("int32", n)),
                T.cuda.LaunchConfig(grid=1, block=threads),
            )
        else:
            T.cuda.launch(
                "add_one",
                (x, y, n),
                grid=T.ceildiv(n, threads),
                block=threads,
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
        obj = build_cuda_host_object(wrapper, target=target, cubin=cubin)
        assert obj.count(cubin) == 1
        path = tmp_path / "wrapper.o"
        path.write_bytes(obj)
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
        subprocess.run(
            [
                *shlex.split(os.environ.get("CC") or "cc"),
                "-shared",
                "-Wl,-z,defs",
                path,
                f"-L{ffi_lib}",
                "-ltvm_ffi",
                f"-L{cuda / 'lib64'}",
                "-lcuda",
                "-lcudart",
                "-o",
                library,
            ],
            check=True,
        )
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
def test_standalone_mixed_launch_sites(host, cubin):
    @T.function
    def mixed_args(
        out: T.Tensor((7,), T.float64), value: T.int32, stream: T.handle, shared: T.int32
    ):
        T.cuda.launch("ping", (), T.cuda.LaunchConfig(grid=1, block=1))
        T.cuda.launch(
            "mixed",
            (
                out.data,
                T.int8(-7),
                T.uint16(65533),
                value,
                T.uint64(4294967297),
                T.float32(1.25),
                T.float64(0.125),
            ),
            T.cuda.LaunchConfig(
                grid=(2, 3, 4), block=(5, 6, 2), stream=stream, dynamic_smem_bytes=shared
            ),
        )

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    obj = build_cuda_host_object(mixed_args, target=target, cubin=cubin)
    assert obj.count(cubin) == 1
    run = _load_object(obj)["mixed_args"]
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
            (out.data, T.Cast("float16", value), T.Cast("bfloat16", value)),
            T.cuda.LaunchConfig(grid=1, block=1),
        )

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    obj = build_cuda_host_object(scalar_bits, target=target, cubin=cubin)
    run = _load_object(obj)["scalar_bits"]
    out = tvm_tirx.runtime.empty((2,), "uint16", tvm_tirx.cuda(0))
    run(out, 1.5)
    np.testing.assert_array_equal(out.numpy(), [0x3E00, 0x3FC0])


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
            "add_one",
            (x, y, 1),
            grid=grid,
            block=(width, 1, depth),
            dynamic_smem_bytes=shared,
            stream=stream,
        )

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    obj = build_cuda_host_object(configured, target=target, cubin=cubin)
    run = _load_object(obj)["configured"]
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
        T.cuda.launch("add_one", (x.data, y.data, 1), T.cuda.LaunchConfig(grid=1, block=1))

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": env.cuda_arch()}, host=host)
    mod = _load_object(build_cuda_host_object(checked, target=target, cubin=cubin))
    run = mod["checked"]
    dev = tvm_tirx.cuda(0)
    x = tvm_tirx.runtime.tensor(np.array([19], dtype="float32"), dev)
    y = tvm_tirx.runtime.empty((1,), "float32", dev)
    for mode, api in enumerate(("cudaSetDevice", "cuDeviceGet")):
        with pytest.raises(RuntimeError, match=api + ": "):
            run(x, y, -1, mode)
        run(x, y, 0, mode)
        dev.sync()
        np.testing.assert_array_equal(y.numpy(), [20])
