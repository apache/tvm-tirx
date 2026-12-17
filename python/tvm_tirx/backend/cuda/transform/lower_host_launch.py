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
"""TVMScript for standalone CUDA launches and module-owned library callbacks."""

from functools import cache

from tvm_ffi import DLDeviceType, get_global_func

from tvm_tirx import ir
from tvm_tirx.script import tirx as T
from tvm_tirx.script.ir_builder import IRBuilder

from ..lang.host import as_handle, host_array

# CUfunction_attribute and CUdevice_attribute values checked against cuda.h
# in lower_host_launch.cc when the compiler is built with CUDA headers.
_STATIC_SMEM = 1
_MAX_DYNAMIC_SMEM = 8
_DEFAULT_SMEM_LIMIT = 8
_OPTIN_SMEM_LIMIT = 97
_LIBRARY_SLOT = "tirx_cuda_library"


def _null():
    return as_handle(T.uint64(0))


def _library_slot():
    slot = T.Call("tirx.static_handle", [_LIBRARY_SLOT], ty=T.Ptr(T.void))
    return T.bind_(slot, name="storage")


def _get_library(init_ptr):
    storage = _library_slot()
    rc = T.call_extern(
        "TVMFFIHandleInitOnce", storage, init_ptr, attrs={"c_header": "tvm/ffi/c_api.h"}, ty="int32"
    )
    with T.if_(rc != 0), T.then_():
        T.evaluate(T.throw_last_error())
    library = host_array("uint64", 1, data=storage, name="library")
    return as_handle(library[0])


def _set_shared_memory(fn, device, shared):
    with T.if_(shared > 0), T.then_():
        static = T.cuda.driver("cuFuncGetAttribute", _STATIC_SMEM, fn, out="int32")
        limit = T.cuda.driver("cuDeviceGetAttribute", _DEFAULT_SMEM_LIMIT, device, out="int32")
        total = T.bind_(shared + T.Cast("int64", static), name="total")
        with T.if_(total > T.Cast("int64", limit)), T.then_():
            optin = T.cuda.driver("cuDeviceGetAttribute", _OPTIN_SMEM_LIMIT, device, out="int32")
            T.assert_(
                total <= T.Cast("int64", optin),
                ("ValueError", ["Requested shared memory exceeds the CUDA device limit"]),
            )
            # Concurrent launches on this device must set the same limit.
            T.cuda.driver("cuFuncSetAttribute", fn, _MAX_DYNAMIC_SMEM, optin - static)


def _make_launch_config(grid, block, shared, device, has_stream, stream):
    # Linux LP64 CUlaunchConfig starts with seven uint32 fields and padding.
    # The pass checks ranges before narrowing. This Python loop emits seven stores.
    config = host_array("uint64", 7, name="config")
    ptr = as_handle(config.data)
    dims = host_array("uint32", 8, data=ptr, name="dims")
    for i, value in enumerate((*grid, *block, shared)):
        T.assign(dims[i], T.Cast("uint32", value))

    _set_stream(config[4], device, has_stream, stream)
    T.assign(config[5], T.uint64(0))  # attrs
    T.assign(config[6], T.uint64(0))  # numAttrs and padding
    return ptr


def _set_stream(field, device, has_stream, stream):
    # The pass specializes this branch. An explicit null selects CUDA's default.
    with T.if_(has_stream):
        with T.then_():
            T.assign(field, T.reinterpret(stream, ty="uint64"))
        with T.else_():
            current = T.call_extern(
                "TVMFFIEnvGetStream",
                int(DLDeviceType.kDLCUDA),
                device,
                attrs={"c_header": "tvm/ffi/extra/c_env_api.h"},
                ty="handle",
            )
            T.assign(field, T.reinterpret(current, ty="uint64"))


@cache
def _launch_template():
    """Build once per process, independently of the image, host target and kernel ABI."""

    @T.function(private=True)
    def launch(
        init_ptr: T.handle,
        name: T.handle,
        params: T.handle,
        gx: T.int64,
        gy: T.int64,
        gz: T.int64,
        bx: T.int64,
        by: T.int64,
        bz: T.int64,
        has_shared: T.bool,
        shared: T.int64,
        has_stream: T.bool,
        stream: T.handle,
    ):
        device = T.cuda.runtime("cudaGetDevice", out="int32")
        library = _get_library(init_ptr)
        # The library is shared, but the CUfunction belongs to the current context.
        kernel = T.cuda.driver("cuLibraryGetKernel", library, name, out="handle")
        fn = T.cuda.driver("cuKernelGetFunction", kernel, out="handle")
        if has_shared:
            _set_shared_memory(fn, device, shared)
        config = _make_launch_config((gx, gy, gz), (bx, by, bz), shared, device, has_stream, stream)
        T.cuda.driver("cuLaunchKernelEx", config, fn, params, _null())

    return launch


def _load_library(image):
    # Bind the actual image in a fresh builder frame. No parser or cache owns the bytes.
    with IRBuilder() as builder, T.function_(private=True):
        T.func_name_("load_library")
        out = T.arg_("out", T.Ptr(T.Ptr(T.void)))
        T.func_ret_type_(T.int32)
        null = _null()
        T.cuda.driver("cuLibraryLoadData", as_handle(out), image, null, null, 0, null, null, 0)
        T.return_(0)
    load = builder.get()
    T.check_well_formed_(load)
    return load


@cache
def _unload_template():
    with IRBuilder() as builder, T.function_(private=True):
        T.func_name_("unload_library")
        T.func_attr({"tirx.is_global_dtor": True})
        library = host_array("uint64", 1, data=_library_slot(), name="library")
        with T.if_(library[0] != T.uint64(0)), T.then_():
            # Destructors have no caller to receive a TVM-FFI exception.
            T.evaluate(
                T.call_extern(
                    "cuLibraryUnload",
                    as_handle(library[0]),
                    attrs={"c_header": "cuda.h"},
                    ty="int32",
                )
            )

    unload = builder.get()
    T.check_well_formed_(unload)
    return unload


def LowerCUDAHostLaunch(cubin: bytes | None = None):
    """Lower checked CUDA calls and named launches into standalone host IR.

    Run after packed entry generation and before LowerTVMBuiltin. Omit the
    image for checked calls alone. Named launches require a cubin and share
    one lazily initialized library across the module.
    """
    lower = get_global_func("tirx.backend.cuda.transform.LowerCUDAHostLaunch")
    if cubin is None:
        return lower(None, None, None)
    image = ir.GenericConst(ir.PtrType(ir.PrimType("void")), cubin)
    return lower(_load_library(image), _unload_template(), _launch_template())
