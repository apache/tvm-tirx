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
import subprocess
import sys
import tempfile
from pathlib import Path

from tvm_tirx import tirx

from .host import _cuda_binary, _validate_cubin


def _requires_cuda_host(mod):
    """Select native CUDA hosts before splitting out generated kernels."""
    from tvm_ffi import get_global_func

    standalone = mod.attrs["cuda.standalone"] if "cuda.standalone" in mod.attrs else None
    if standalone is not None and not isinstance(standalone, bool):
        raise TypeError("cuda.standalone must be a boolean")
    return (
        standalone
        or "cuda.cubin" in mod.attrs
        or get_global_func("tirx.backend.cuda.transform.HasCheckedCalls")(mod)
    )


def _prepare_cuda_host(mod, target, host):
    """Bind user calls before SplitHostDevice introduces generated kernel calls."""
    from tvm_ffi import get_global_func

    from .transform.lower_host_launch import _cubin_images

    if target is None or target.kind.name != "cuda":
        raise ValueError("Expected a CUDA device target")
    if host.kind.name not in ("c", "llvm"):
        raise ValueError("Direct CUDA host objects require a C or LLVM host backend")
    if not sys.platform.startswith("linux") or sys.maxsize <= 2**32:
        raise ValueError("Direct CUDA host objects require 64-bit Linux")
    if mod.get_attr("external_mods"):
        raise ValueError("Direct CUDA host objects cannot import external runtime modules")

    if "cuda.standalone" in mod.attrs:
        mod = mod.without_attr("cuda.standalone")
    images = {}
    if "cuda.cubin" in mod.attrs:
        images = _cubin_images(mod.attrs["cuda.cubin"])
        for symbol, image in images.items():
            _validate_cubin(image, symbol or None)
        mod = mod.without_attr("cuda.cubin")
    bind = get_global_func("tirx.backend.cuda.transform.BindCUDAHostCalls")
    return bind(mod, images, True), images


def _lower_cuda_host(mod, images, devices):
    """Lower all device groups before LowerTVMBuiltin rewrites packed calls."""
    from .transform.lower_host_launch import _lower_cuda_host_launch

    generated = [_cuda_binary(device) for device in devices]
    lowered = _lower_cuda_host_launch(images, generated)(mod)
    if not images and not generated:
        return lowered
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


def _emit_cuda_host(mod, host_module, host):
    """Keep a relocatable object for both JIT and export_library."""
    import tvm_ffi.libinfo

    from tvm_tirx import codegen, libinfo
    from tvm_tirx.support.cc import _compiler_command
    from tvm_tirx.support.nvcc import find_cuda_path

    cc = _compiler_command(os.environ.get("CC") or "cc")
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
        names = set()
        for func in mod.functions.values():
            symbol = func.attrs.get("global_symbol")
            if not symbol or func.attrs.get("declaration"):
                continue
            names.add(symbol.removeprefix("__tvm_ffi_"))
            # Both native backends emit an alias for the packed entry point.
            if func.attrs.get("tirx.is_entry_func"):
                names.add("main")
        obj = codegen.load_static_library(str(work / "wrapper.o"), sorted(names))
    return codegen.Executable(obj, fcompile=_link_cuda_host, keep_module_alive=False)
