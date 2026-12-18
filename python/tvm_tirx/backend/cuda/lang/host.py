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


def driver(name: str, *args, out: str | None = None):
    """Emit a checked CUDA Driver call in a standalone host function.

    For an API writing an int or opaque handle through its first argument, specify
    out="int32" or out="handle" and pass only the remaining arguments. The builder
    inserts the output pointer and returns a read of the result after the check.
    Omit out for a statement with all arguments supplied explicitly.
    """
    return _emit(driver_call, name, args, out)


def runtime(name: str, *args, out: str | None = None):
    """Emit a checked CUDA Runtime call with the same output convention as driver."""
    return _emit(runtime_call, name, args, out)
