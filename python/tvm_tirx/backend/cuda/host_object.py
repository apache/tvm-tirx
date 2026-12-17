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
"""Lower explicit host launches into a relocatable Linux host object."""

import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from tvm_tirx import tirx


def build_cuda_host_object(mod, *, target, cubin: bytes | None = None) -> bytes:
    """Compile CUDA host TIRx for the native 64-bit Linux CPU.

    Supply one raw cubin for named kernel launches. Host functions that only
    call the CUDA Driver or Runtime API can omit it.
    Use a CUDA target with a C or LLVM host. The relocatable ELF exports TVM-FFI
    entry points. Link it with TVM-FFI, the CUDA driver and cudart,
    or load it with TVM-FFI ORC after making the CUDA libraries visible.
    Each launch can specify grid, block, stream and dynamic shared memory.
    Kernel operand types at each site must match the cubin entry's ABI.
    """
    from tvm_tirx import IRModule
    from tvm_tirx.tirx._compile import _compile

    if isinstance(mod, tirx.Function):
        mod = IRModule.from_expr(mod)
    if cubin is not None:
        if "cuda.cubin" in mod.attrs:
            raise ValueError("Supply the cubin once, either on the module or as cubin=")
        mod = mod.with_attr("cuda.cubin", cubin)
    return _compile(mod, target, "default", cuda_object=True)


def _uses_direct_calls(mod, *, named_launches):
    """Recognize checked calls and unresolved launches without claiming device imports."""
    import tvm_ffi

    from tvm_tirx import ir

    found = False

    def visit(call):
        nonlocal found
        name = getattr(call.op, "name", None)
        if name == "tirx.call_extern" and call.attrs and "cuda_check" in call.attrs:
            found = True
        if (
            named_launches
            and name == "tirx.call_ffi_kernel"
            and getattr(call.attrs, "launch_fields", None)
        ):
            found = True

    tvm_ffi.structural_walk(mod, (ir.Call, visit))
    return found


def _lower_cuda_host(mod, devices, target, host, *, required):
    """Return direct host IR, or None to retain ordinary device and packed calls."""
    from tvm_tirx.backend.cuda.transform import LowerCUDAHostLaunch

    has_imports = bool(devices or mod.get_attr("external_mods"))
    image = mod.attrs.get("cuda.cubin")
    if "cuda.cubin" in mod.attrs:
        if not (
            isinstance(image, bytes)
            and len(image) >= 64
            and image.startswith(b"\x7fELF\x02\x01\x01")
            and int.from_bytes(image[18:20], "little") == 190
        ):
            raise ValueError("Expected a 64-bit little-endian CUDA ELF cubin")
    elif not required and not _uses_direct_calls(
        mod, named_launches=not has_imports and host.kind.name != "cuda_host"
    ):
        return None

    if target is None or target.kind.name != "cuda":
        raise ValueError("Expected a CUDA device target")
    if host.kind.name not in ("c", "llvm"):
        raise ValueError("Direct CUDA host objects require a C or LLVM host backend")
    if not sys.platform.startswith("linux") or sys.maxsize <= 2**32:
        raise ValueError("Direct CUDA host objects require 64-bit Linux")
    if has_imports:
        raise ValueError("Expected only host functions with launches into the supplied cubin")
    if image is not None:
        mod = mod.without_attr("cuda.cubin")
    lowered = LowerCUDAHostLaunch(image)(mod)
    # Kernel argument slots expose their storage type only after launch lowering.
    lowered = tirx.transform.BF16ComputeLegalize()(lowered)
    return tirx.transform.BF16StorageLegalize()(lowered)


def _link_cuda_host(output, objects, **kwargs):
    """Resolve native dependencies only when a shared library is requested."""
    import tvm_ffi.libinfo

    from tvm_tirx.support import cc
    from tvm_tirx.support.nvcc import find_cuda_path

    ffi = Path(tvm_ffi.libinfo.find_libtvm_ffi()).parent
    cuda = Path(find_cuda_path()) / "lib64"
    libs = [f"-L{ffi}", "-ltvm_ffi", f"-L{cuda}", "-lcuda", "-lcudart"]
    cc.create_shared(output, [*objects, *libs], **kwargs)


def _emit_cuda_host(mod, host_module, host, *, object_only):
    """Keep a relocatable object for both JIT and export_library."""
    import tvm_ffi.libinfo

    from tvm_tirx import codegen, libinfo
    from tvm_tirx.support.nvcc import find_cuda_path

    cc = shlex.split(os.environ.get("CC") or "cc")
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        if host.kind.name == "c":
            includes = [*tvm_ffi.libinfo.include_paths(), Path(find_cuda_path()) / "include"]
            # Generic C codegen spells the IEEE binary16 type "half".
            (work / "host.c").write_text(
                "#ifdef __FLT16_MANT_DIG__\ntypedef _Float16 half;\n#endif\n"
                + host_module.inspect_source(),
                encoding="utf-8",
            )
            # C host stack storage is reused through typed tensor views.
            subprocess.run(
                [
                    *cc,
                    "-std=gnu11",
                    "-O2",
                    "-fPIC",
                    "-Werror=implicit-function-declaration",
                    "-Werror=incompatible-pointer-types",
                    *[f"-I{path}" for path in includes],
                    "-fno-strict-aliasing",
                    f"-I{libinfo.find_include_path()}",
                    "-c",
                    "host.c",
                    "-o",
                    "host.o",
                ],
                cwd=work,
                check=True,
            )
        else:
            host_module.write_to_file(str(work / "host.o"))
        # ORC cannot resolve hidden compiler-rt/libgcc helpers from the process.
        compiler_rt = subprocess.check_output([*cc, "-print-libgcc-file-name"], text=True).strip()
        subprocess.run(
            [
                *cc,
                "-nostdlib",
                "-r",
                # GNU ld can assign a VMA to libgcc's non-allocated build notes.
                # Keep it zero so ORC does not map the notes over unwind records.
                "-Wl,--section-start=.gnu.build.attributes=0",
                "host.o",
                compiler_rt,
                "-o",
                "wrapper.o",
            ],
            cwd=work,
            check=True,
        )
        if object_only:
            return (work / "wrapper.o").read_bytes()
        names = [
            symbol.removeprefix("__tvm_ffi_")
            for func in mod.functions.values()
            if (symbol := func.attrs.get("global_symbol"))
        ]
        obj = codegen.load_static_library(str(work / "wrapper.o"), names)
    return codegen.Executable(obj, fcompile=_link_cuda_host, keep_module_alive=False)
