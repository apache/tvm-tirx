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
"""TVMScript builders for checked CUDA host calls with optional output parameters."""

from __future__ import annotations

from functools import partial


def _checked_call(api, name, args):
    from tvm_tirx.tirx.op import call_extern

    if not isinstance(name, str) or not name.isascii() or not name.isidentifier():
        raise ValueError(f"Expected a CUDA C function name, got {name!r}")
    return call_extern(name, *args, ty="int32", attrs={"cuda_check": api})


def driver_call(name: str, *args):
    """Call a CUresult API as a statement in a standalone host wrapper.

    Use with T.evaluate. LowerCUDAHostLaunch checks the result and reports
    errors through TVM-FFI. Use T.call_extern for APIs returning other types.
    """
    return _checked_call("driver", name, args)


def runtime_call(name: str, *args):
    """Call a cudaError_t API with the same checked statement contract as driver_call."""
    return _checked_call("runtime", name, args)


def as_handle(value):
    """View pointer bits as a void pointer in a CUDA host call."""
    from tvm_tirx.script import tirx as T

    return T.reinterpret(value, ty="handle")


def host_array(dtype, count, *, data=None, name):
    """Bind an aligned host tensor view, allocating stack words if needed."""
    from tvm_tirx.script import tirx as T

    if data is None:
        # Host stack even inside a CUDA device scope. A word holds a pointer or an int.
        data = T.stack_alloca("shape", count)
    ty = T.Tensor((count,), dtype, data_alignment=8)
    return T.bind_(T.decl_tensor(data, ty_args=[ty]), name=name)


def _emit(call, name, args, out):
    from tvm_tirx.script import tirx as T

    if out is None:
        return T.evaluate(call(name, *args))
    if out not in ("int32", "handle"):
        raise ValueError("CUDA output must be 'int32' or 'handle'")
    result = host_array("uint64" if out == "handle" else "int32", 1, name=f"{name}_out")
    T.evaluate(call(name, as_handle(result.data), *args))
    return as_handle(result[0]) if out == "handle" else result[0]


class _Signature:
    """One checked API. Count inputs apart from a known leading output pointer."""

    def __init__(self, inputs, out=None):
        self.inputs = inputs
        self.out = out

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, api, owner):
        if api is None:
            return self

        def emit(*args, out=None):
            if out is not None and out != self.out:
                raise TypeError(f"{self.name} does not support out={out!r}")
            if self.out and out is None and len(args) == self.inputs + 1:
                # Keep the C spelling with an explicit first output pointer.
                from tvm_tirx import ir

                if not isinstance(args[0], ir.Expr) or not isinstance(args[0].ty, ir.PtrType):
                    raise TypeError(f"{self.name} expects an output pointer as argument 1")
                return api(self.name, *args)
            if len(args) != self.inputs:
                raise TypeError(f"{self.name} expects {self.inputs} inputs, got {len(args)}")
            return api(self.name, *args, out=self.out)

        return emit


class _CheckedAPI:
    """Both spellings use the same checked call and host output storage."""

    def __init__(self, call, prefix):
        self._call = call
        self._prefix = prefix

    def __call__(self, name: str, *args, out: str | None = None):
        return _emit(self._call, name, args, out)

    def __getattr__(self, name):
        suffix = name.removeprefix(self._prefix)
        if suffix == name or not suffix[:1].isupper():
            raise AttributeError(name)
        # Unlisted status-returning APIs still accept explicit out=.
        return partial(self, name)


class _Driver(_CheckedAPI):
    """Checked Driver API calls returning CUresult."""

    cuInit = _Signature(1)
    cuDeviceGet = _Signature(1, "int32")
    cuDeviceGetCount = _Signature(0, "int32")
    cuDeviceGetAttribute = _Signature(2, "int32")
    cuCtxGetCurrent = _Signature(0, "handle")
    cuLibraryLoadData = _Signature(7, "handle")
    cuLibraryGetKernel = _Signature(2, "handle")
    cuKernelGetFunction = _Signature(1, "handle")
    cuFuncGetAttribute = _Signature(2, "int32")
    cuFuncSetAttribute = _Signature(3)
    cuLaunchKernelEx = _Signature(4)
    cuEventRecord = _Signature(2)
    cuStreamWaitEvent = _Signature(3)


class _Runtime(_CheckedAPI):
    """Checked Runtime API calls returning cudaError_t."""

    cudaGetDevice = _Signature(0, "int32")
    cudaGetDeviceCount = _Signature(0, "int32")
    cudaSetDevice = _Signature(1)
    cudaDeviceSynchronize = _Signature(0)


driver = _Driver(driver_call, "cu")
runtime = _Runtime(runtime_call, "cuda")


def _event_stream(event, value):
    from tvm_tirx import ir
    from tvm_tirx.tirx.script.ir_builder.ir import _launch_stream

    if value is None:
        value = _launch_stream.get()
    if value is None:
        raise ValueError("Supply stream= or use a T.cuda.stream scope for this event")
    for name, handle in (("event", event), ("stream", value)):
        if not isinstance(handle, ir.Expr) or not isinstance(handle.ty, ir.PtrType):
            raise TypeError(f"Expected a CUDA {name} handle")
    return value


def record_event(event, *, stream=None):
    """Record an existing CUDA event on an explicit or scoped stream."""
    return driver.cuEventRecord(event, _event_stream(event, stream))


def wait_event(event, *, stream=None):
    """Enqueue a dependency on an existing CUDA event without synchronizing the host."""
    return driver.cuStreamWaitEvent(_event_stream(event, stream), event, 0)
