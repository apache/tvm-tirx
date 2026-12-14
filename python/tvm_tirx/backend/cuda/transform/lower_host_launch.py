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
"""Lower CUDA launches into ordinary host IR and external C calls."""

import tvm_ffi

from tvm_tirx import ir, tirx
from tvm_tirx.ir.transform import module_pass
from tvm_tirx.tirx import op

# CUDA driver ABI values checked against the installed toolkit in host_image.c.
_CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8
_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97


def _alloc(stmts, name, dtype, count=1):
    ty = tirx.TensorType((count,), dtype, align=8)
    var = ir.Var(name, ty)
    # stack_alloca("shape") allocates aligned int64 words in the host entry block,
    # even inside a CUDA device_context. Each supported scalar fits in one word.
    storage = op.stack_alloca("shape", count)
    stmts.append(ir.Bind(var, ir.Call("tirx.decl_tensor", [storage], ty_args=[ty])))
    return var


def _string_address(text):
    return op.reinterpret(op.reinterpret(ir.StringImm(text), ty="handle"), ty="uint64")


def _handle(value):
    return op.reinterpret(value, ty="handle")


def _check_status(stmts, name, status, *, runtime=False):
    """Convert a CUDA status into a TVM-FFI error at the failing call site."""
    failure = []
    parts = _alloc(failure, "error_parts", "uint64", 2)
    failure.append(ir.TensorStore(parts, [0], _string_address(f"{name}: ")))
    if runtime:
        message = op.call_extern(
            "cudaGetErrorString", status, attrs={"c_header": "cuda_runtime_api.h"}, ty="handle"
        )
        failure.append(ir.TensorStore(parts, [1], op.reinterpret(message, ty="uint64")))
    else:
        lookup = op.call_extern(
            "cuGetErrorString",
            status,
            _handle(op.address_of(parts[1])),
            attrs={"c_header": "cuda.h"},
            ty="int32",
        )
        fallback = ir.TensorStore(parts, [1], _string_address("unknown CUDA error"))
        failure.append(ir.If(lookup != 0, fallback, None))
    failure.append(
        ir.Evaluate(
            op.call_extern(
                "TVMFFIErrorSetRaisedFromCStrParts",
                "RuntimeError",
                _handle(parts.data),
                2,
                attrs={"c_header": "tvm/ffi/c_api.h"},
                ty="void",
            )
        )
    )
    failure.append(ir.Evaluate(op.throw_last_error()))
    stmts.append(ir.If(status != 0, failure, None))


def _cuda_call(stmts, name, *args, runtime=False):
    header = "cuda_runtime_api.h" if runtime else "cuda.h"
    status = ir.Var("status", "int32")
    call = op.call_extern(name, *args, attrs={"c_header": header}, ty="int32")
    stmts.append(ir.Bind(status, call))
    _check_status(stmts, name, status, runtime=runtime)


def _require(condition, message):
    return ir.AssertStmt(condition, ir.StringImm("ValueError"), [ir.StringImm(message)])


def _set_shared_memory(stmts, function, device, shared):
    body = []
    static = _alloc(body, "static_bytes", "int32")
    limit = _alloc(body, "default_limit", "int32")
    _cuda_call(
        body,
        "cuFuncGetAttribute",
        _handle(static.data),
        _CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
        function,
    )
    _cuda_call(
        body,
        "cuDeviceGetAttribute",
        _handle(limit.data),
        _CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
        device,
    )
    total = shared + tirx.Cast("int64", static[0])
    optin = []
    maximum = _alloc(optin, "optin_limit", "int32")
    _cuda_call(
        optin,
        "cuDeviceGetAttribute",
        _handle(maximum.data),
        _CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        device,
    )
    optin.append(
        _require(
            total <= tirx.Cast("int64", maximum[0]),
            "Requested shared memory exceeds the CUDA device limit",
        )
    )
    # Concurrent calls on a device must always set the same limit.
    _cuda_call(
        optin,
        "cuFuncSetAttribute",
        function,
        _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        maximum[0] - static[0],
    )
    body.append(ir.If(total > tirx.Cast("int64", limit[0]), optin, None))
    stmts.append(ir.If(shared > 0, body, None))


def _launch_config(stmts, dimensions, shared, stream):
    # Linux LP64 CUlaunchConfig. host_image.c checks all offsets at build time.
    config = _alloc(stmts, "config", "uint64", 7)
    ty = tirx.TensorType((8,), "uint32", align=8)
    words = ir.Var("dimensions", ty)
    view = ir.Call("tirx.decl_tensor", [_handle(config.data)], ty_args=[ty])
    stmts.append(ir.Bind(words, view))
    for i, value in enumerate([*dimensions, shared]):
        stmts.append(ir.TensorStore(words, [i], tirx.Cast("uint32", value)))
    stmts.append(ir.TensorStore(config, [4], op.reinterpret(stream, ty="uint64")))
    # attrs and numAttrs are both zero for the supported launch fields.
    for i in (5, 6):
        stmts.append(ir.TensorStore(config, [i], ir.IntImm("uint64", 0)))
    return _handle(config.data)


def _lower_launch(call):
    """Materialize the device ABI values and the driver's void** argument vector."""
    attrs = call.attrs
    if attrs is None or attrs.num_kernel_args < 0 or not isinstance(call.args[0], ir.StringImm):
        raise ValueError("Direct host compilation requires a named kernel with a CUDA LaunchConfig")
    split = 1 + attrs.num_kernel_args
    fields = dict(zip(attrs.launch_fields, call.args[split:], strict=True))
    dims = [f"{field}.{axis}" for field in ("grid", "block") for axis in "xyz"]
    unsupported = fields.keys() - {*dims, "dynamic_smem_bytes", "stream"}
    if attrs.kernel_attrs:
        raise ValueError("Direct CUDA host objects do not yet support kernel attributes")
    if unsupported:
        raise ValueError(f"Unsupported direct CUDA launch attributes: {sorted(unsupported)}")
    stmts = []
    null = op.reinterpret(ir.IntImm("uint64", 0), ty="handle")
    params = null
    if split > 1:
        pointers = _alloc(stmts, "parameters", "uint64", split - 1)
        for i, arg in enumerate(call.args[1:split]):
            if isinstance(arg.ty, ir.PtrType) and not isinstance(
                arg.ty.element_type, tirx.TensorMapType
            ):
                value = op.reinterpret(arg, ty="uint64")
            elif isinstance(arg.ty, ir.PrimType) and str(arg.ty.dtype) in {
                "int8",
                "uint8",
                "int16",
                "uint16",
                "int32",
                "uint32",
                "int64",
                "uint64",
                "float16",
                "bfloat16",
                "float32",
                "float64",
            }:
                value = arg
            else:
                raise ValueError(f"Unsupported direct CUDA kernel argument type: {arg.ty}")
            slot = _alloc(stmts, "arg", value.ty.dtype)
            stmts.append(ir.TensorStore(slot, [0], value))
            stmts.append(ir.TensorStore(pointers, [i], op.reinterpret(slot.data, ty="uint64")))
        params = op.reinterpret(pointers.data, ty="handle")

    uint32_max = ir.IntImm("int64", 0xFFFFFFFF)
    dimensions = []
    for key in dims:
        value = ir.Var(key.replace(".", "_"), "int64")
        stmts.append(ir.Bind(value, tirx.Cast("int64", fields[key])))
        dimensions.append(value)
        stmts.append(_require(value > 0, "Invalid CUDA launch dimension"))
        stmts.append(_require(value <= uint32_max, "Invalid CUDA launch dimension"))
    shared = ir.IntImm("int64", 0)
    if "dynamic_smem_bytes" in fields:
        shared = ir.Var("shared", "int64")
        stmts.append(ir.Bind(shared, tirx.Cast("int64", fields["dynamic_smem_bytes"])))
        stmts.append(_require(shared >= 0, "Invalid shared memory size"))
        stmts.append(_require(shared <= uint32_max, "Invalid shared memory size"))

    device = _alloc(stmts, "device", "int32")
    _cuda_call(stmts, "cudaGetDevice", _handle(device.data), runtime=True)
    library = ir.Var("library", "handle")
    stmts.append(ir.Bind(library, op.call_extern("tirx_cuda_library", ty="handle")))
    stmts.append(ir.If(op.isnullptr(library), ir.Evaluate(op.throw_last_error()), None))
    kernel = _alloc(stmts, "kernel", "uint64")
    _cuda_call(stmts, "cuLibraryGetKernel", _handle(kernel.data), library, call.args[0])
    function = _alloc(stmts, "function", "uint64")
    _cuda_call(stmts, "cuKernelGetFunction", _handle(function.data), _handle(kernel[0]))
    if "dynamic_smem_bytes" in fields:
        _set_shared_memory(stmts, _handle(function[0]), device[0], shared)

    stream = fields.get("stream")
    if stream is None:
        stream = op.call_extern(
            "TVMFFIEnvGetStream",
            int(tvm_ffi.DLDeviceType.kDLCUDA),
            device[0],
            attrs={"c_header": "tvm/ffi/extra/c_env_api.h"},
            ty="handle",
        )
    config = _launch_config(stmts, dimensions, shared, stream)
    _cuda_call(stmts, "cuLaunchKernelEx", config, _handle(function[0]), params, null)
    return ir.SeqStmt(stmts, loc=call.loc)


@module_pass(opt_level=0, name="LowerCUDAHostLaunch")
class LowerCUDAHostLaunch:
    """Lower explicit CUDA host launches to C ABI calls before host code generation.

    Apply to the host module after packed entry generation and before LowerTVMBuiltin.
    Each named kernel is resolved from the cubin linked with the host object.
    The resulting IR can be sent to the standard C or LLVM backend.
    """

    def transform_module(self, mod, _ctx):
        def lower_evaluate(stmt, mutator):
            call = stmt.value
            if isinstance(call, ir.Call) and getattr(call.op, "name", "") == "tirx.call_ffi_kernel":
                return _lower_launch(call)
            return mutator.default_mutate(stmt)

        def lower_bind(stmt, mutator):
            # MakePackedAPI binds the status and returns on failure. Set the FFI
            # error before that return so a bad device never reports a stale error.
            call = stmt.value
            if (
                isinstance(call, ir.Call)
                and getattr(call.op, "name", "") == "tirx.call_extern"
                and call.args[0].value == "TVMBackendSetDevice"
                and isinstance(call.args[1], ir.IntImm)
                and int(call.args[1]) == tvm_ffi.DLDeviceType.kDLCUDA
            ):
                set_device = op.call_extern(
                    "cudaSetDevice",
                    call.args[2],
                    attrs={"c_header": "cuda_runtime_api.h"},
                    ty="int32",
                )
                stmts = [ir.Bind(stmt.var, set_device)]
                _check_status(stmts, "cudaSetDevice", stmt.var, runtime=True)
                return ir.SeqStmt(stmts, loc=stmt.loc)
            return mutator.default_mutate(stmt)

        def lower_call(call, mutator):
            if getattr(call.op, "name", "") == "tirx.call_ffi_kernel":
                raise ValueError("A direct CUDA launch must be used as a statement")
            return mutator.default_mutate(call)

        return tvm_ffi.structural_mutate(
            mod, [(ir.Evaluate, lower_evaluate), (ir.Bind, lower_bind), (ir.Call, lower_call)]
        )
