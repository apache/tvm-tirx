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
"""Export standalone tvm-ffi host C++ with independently compiled CUDA binaries."""

import json
from pathlib import Path

from tvm_ffi import Module, load_module

from tvm_tirx.backend.config import parse_backend_config


def _validate_cubin(cubin, symbol=None):
    if not (
        isinstance(cubin, bytes)
        and len(cubin) >= 64
        and cubin.startswith(b"\x7fELF\x02\x01\x01")
        and int.from_bytes(cubin[18:20], "little") == 190  # EM_CUDA
    ):
        label = f" for {symbol!r}" if symbol is not None else ""
        raise ValueError(f"Expected a 64-bit little-endian CUDA ELF cubin{label}")


def _cuda_binary(device_mod):
    """Return one built CUDA image and its symbols, compiling source fallback once."""
    if device_mod.kind != "cuda":
        raise ValueError(f"Expected a CUDA device import, got {device_mod.kind!r}")
    binary, fmt, names = device_mod["__tvm_cuda_binary"]()
    if fmt == "cuda":
        from .compiler import compile_source

        config = parse_backend_config(device_mod.inspect_source("backend_config") or "{}")
        arch = config.get("cuda", {}).get("arch")
        target = {"kind": "cuda", "arch": arch} if arch is not None else None
        result = compile_source(bytes(binary).decode(), config, target=target)
        binary, fmt = result.binary, result.target_format
    if fmt not in ("cubin", "fatbin", "ptx"):
        raise ValueError(f"Cannot embed CUDA format {fmt!r}")
    names = tuple(str(name) for name in names)
    # cuLibraryLoadData accepts PTX as a null-terminated string.
    binary = bytes(binary)
    if fmt == "ptx" and not binary.endswith(b"\0"):
        binary += b"\0"
    return binary, names


def export_cuda_host(mod: Module, *, cubin: bytes | None = None) -> str:
    """Return C++ host source with embedded device binaries.

    Build with a CUDA Target whose host is ``cuda_host``. Each device import
    retains its own architecture and BackendConfig. This export preserves those
    binary boundaries; compiling the returned host source does not invoke a
    device compiler. Link the result with tvm-ffi, cudart and the CUDA driver.
    The resulting library needs only those libraries at runtime.

    Source-only fallback imports are compiled using their serialized settings.
    Binary imports work after a save/load roundtrip, without original source.

    For a host-only module, pass one raw cubin to resolve every kernel name
    directly against that image. The typed operands at each launch site must
    match the device ABI. This form uses no CUDA runtime module or FunctionInfo
    table, and launch fields may differ between sites calling the same entry.
    """
    if not isinstance(mod, Module):
        raise TypeError("export_cuda_host expects a runtime Module")
    if mod.kind != "c" or "cu" not in mod.get_write_formats():
        raise ValueError("Expected a source module built with host='cuda_host'")
    host_source = mod.inspect_source()
    if not host_source:
        raise ValueError("CUDA-host module has no source")
    binaries = []
    visited, symbols = set(), set()

    def collect(device_mod):
        if device_mod in visited:
            return
        visited.add(device_mod)
        for imported in device_mod.imports:
            collect(imported)
        binary, names = _cuda_binary(device_mod)
        duplicate = symbols.intersection(names)
        if duplicate:
            raise ValueError(f"Duplicate CUDA kernel symbols: {sorted(duplicate)}")
        symbols.update(names)
        binaries.append((binary, names))

    if cubin is not None:
        if mod.imports:
            raise ValueError("Passing a raw cubin requires a host module with no device imports")
        _validate_cubin(cubin)
        binaries.append((cubin, ()))
    for imported in mod.imports:
        collect(imported)
    source = [
        "#define TVM_FFI_CUBIN_LAUNCHER_USE_DRIVER_API 1",
        "#include <tvm/ffi/extra/cuda/cubin_launcher.h>",
        "#include <cstring>",
    ]
    for index, (binary, _) in enumerate(binaries):
        # PTX must be NUL terminated; an extra trailing byte is harmless for ELF/fatbin.
        values = [str(value) for value in binary] + ["0"]
        lines = [",".join(values[start : start + 32]) for start in range(0, len(values), 32)]
        source.append(
            f"alignas(64) static const unsigned char tvm_cuda_binary_{index}[] = {{\n"
            + ",\n".join(lines)
            + "\n};"
        )
    source.append("static CUkernel tvm_cuda_host_get_kernel(const char* name) {")
    for index, (_, names) in enumerate(binaries):
        match = " || ".join(f"std::strcmp(name, {json.dumps(name)}) == 0" for name in names)
        if match:
            source.append(
                f"  if ({match}) {{\n"
                f"    static tvm::ffi::CubinModule module(tvm_cuda_binary_{index});\n"
                "    return module.GetKernel(name).GetHandle();\n  }"
            )
    if cubin is None:
        source.append('  TVM_FFI_THROW(ValueError) << "Unknown CUDA kernel: " << name;')
    else:
        source.extend(
            [
                "  static tvm::ffi::CubinModule module(tvm_cuda_binary_0);",
                "  return module.GetKernel(name).GetHandle();",
            ]
        )
    source.append("}")
    source.append(host_source)
    return "\n\n".join(source)


def build_cuda_host(mod: Module, *, cubin: bytes | None = None) -> str:
    """Build a standalone host shared library on Linux and return its cached path.

    The CPU compiler needs CUDA headers, cudart and the driver library. Set
    CUDA_PATH to the toolkit root when nvcc is absent. Pass an optional raw
    cubin as in :func:`export_cuda_host`. The resulting library can be copied
    to another compatible host and loaded with TVM-FFI.
    """
    import tvm_ffi.cpp

    from tvm_tirx.support.nvcc import find_cuda_path

    source = export_cuda_host(mod, cubin=cubin)
    cuda = Path(find_cuda_path())
    return tvm_ffi.cpp.build_inline(
        name="tirx_cuda_host",
        cpp_sources=source,
        backend="cpu",
        extra_include_paths=[str(cuda / "include")],
        extra_ldflags=[f"-L{cuda / 'lib64'}", "-lcuda", "-lcudart"],
    )


def jit_cuda_host(mod: Module, *, cubin: bytes | None = None) -> Module:
    """Build and load the standalone TVM-FFI entry points on Linux.

    Accepts the same module and optional raw cubin as :func:`build_cuda_host`.
    """
    return load_module(build_cuda_host(mod, cubin=cubin), keep_module_alive=False)
