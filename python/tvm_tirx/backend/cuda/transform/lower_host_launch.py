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

"""TVMScript callbacks for the lifetime of one module-owned CUDA library."""

from tvm_ffi import get_global_func

from tvm_tirx import ir


def LowerCUDAHostLaunch(cubin: bytes):
    """Lower checked CUDA calls and named launches into standalone host IR.

    Run after packed entry generation and before LowerTVMBuiltin. The generated
    module owns one read-only copy of the cubin and one lazily initialized handle.
    The C and LLVM host backends consume the same module.
    """
    from tvm_tirx.script import tirx as T

    image = ir.GenericConst(ir.PtrType(ir.PrimType("void")), cubin)

    @T.function(private=True)
    def load_library(out: T.Ptr(T.Ptr(T.void))) -> T.int32:
        null = T.reinterpret(T.uint64(0), ty="handle")
        T.evaluate(
            T.cuda.driver_call(
                "cuLibraryLoadData",
                T.reinterpret(out, ty="handle"),
                image,
                null,
                null,
                0,
                null,
                null,
                0,
            )
        )
        return 0

    @T.function(private=True)
    def unload_library():
        T.func_attr({"tirx.is_global_dtor": True})
        slot = T.Call("tirx.static_handle", ["tirx_cuda_library"], ty=T.Ptr(T.void))
        library = T.decl_tensor(slot, ty_args=[T.Tensor((1,), T.uint64, data_alignment=8)])
        if library[0] != T.uint64(0):
            # Destructors have no caller to receive a TVM-FFI exception.
            T.evaluate(
                T.call_extern(
                    "cuLibraryUnload",
                    T.reinterpret(library[0], ty="handle"),
                    attrs={"c_header": "cuda.h"},
                    ty="int32",
                )
            )

    return get_global_func("tirx.backend.cuda.transform.LowerCUDAHostLaunch")(
        load_library, unload_library
    )
