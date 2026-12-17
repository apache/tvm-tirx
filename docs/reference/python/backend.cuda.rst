..  Licensed to the Apache Software Foundation (ASF) under one
    or more contributor license agreements.  See the NOTICE file
    distributed with this work for additional information
    regarding copyright ownership.  The ASF licenses this file
    to you under the Apache License, Version 2.0 (the
    "License"); you may not use this file except in compliance
    with the License.  You may obtain a copy of the License at

..    http://www.apache.org/licenses/LICENSE-2.0

..  Unless required by applicable law or agreed to in writing,
    software distributed under the License is distributed on an
    "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
    KIND, either express or implied.  See the License for the
    specific language governing permissions and limitations
    under the License.

tvm_tirx.backend.cuda
=====================

.. automodule:: tvm_tirx.backend.cuda
   :no-members:

.. currentmodule:: tvm_tirx.backend.cuda

Namespaces
----------

* :doc:`tvm_tirx.backend.cuda.op <backend.cuda.op>`
* :doc:`tvm_tirx.backend.cuda.lang <backend.cuda.lang>`
* :doc:`tvm_tirx.backend.cuda.layout <backend.cuda.layout>`
* :doc:`tvm_tirx.backend.cuda.script <backend.cuda.script>`
* :doc:`tvm_tirx.backend.cuda.transform <backend.cuda.transform>`
* :doc:`tvm_tirx.backend.cuda.axis <backend.cuda.axis>`
* :doc:`tvm_tirx.backend.cuda.backend_config <backend.cuda.backend_config>`
* :doc:`tvm_tirx.backend.cuda.codegen <backend.cuda.codegen>`
* :doc:`tvm_tirx.backend.cuda.compiler <backend.cuda.compiler>`
* :doc:`tvm_tirx.backend.cuda.iket <backend.cuda.iket>`
* :doc:`tvm_tirx.backend.cuda.launch <backend.cuda.launch>`
* :doc:`tvm_tirx.backend.cuda.ptx <backend.cuda.ptx>`
* :doc:`tvm_tirx.backend.cuda.runtime.locality_domain <backend.cuda.runtime.locality_domain>`
* :doc:`tvm_tirx.backend.cuda.thread_scope <backend.cuda.thread_scope>`
* :doc:`tvm_tirx.backend.cuda.tile <backend.cuda.tile>`

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   backend.cuda.axis
   backend.cuda.backend_config
   backend.cuda.codegen
   backend.cuda.compiler
   backend.cuda.iket
   backend.cuda.launch
   backend.cuda.ptx
   backend.cuda.runtime.locality_domain
   backend.cuda.thread_scope
   backend.cuda.tile

Classes
-------

.. autosummary::
   :toctree: generated/

   BackendConfig

Functions
---------

.. autosummary::
   :toctree: generated/

   build_cuda_host
   export_cuda_host
   jit_cuda_host
   register_backend
   script_namespaces
   script_namespace

Launch a kernel from a precompiled cubin
----------------------------------------

A host function can launch a named entry from an existing cubin. For example,
suppose ``add_one.cubin`` exports ``add_one(const float* x, float* y, int n)``
with C linkage. Attach its raw bytes to the IRModule and compile it with
the usual ``tvm_tirx.compile`` entry point.

.. code-block:: python

   from pathlib import Path

   import tvm_tirx
   from tvm_tirx.script import ir as I
   from tvm_tirx.script import tirx as T

   n = T.dynamic("n", dtype="int32")

   @T.function
   def wrapper(x: T.Tensor((n,), T.float32), y: T.Tensor((n,), T.float32), threads: T.int32):
       if n > 0:
           T.cuda.launch("add_one", T.ceildiv(n, threads), threads, (x.data, y.data, n))

   image = Path("add_one.cubin").read_bytes()
   program = tvm_tirx.IRModule.from_expr(wrapper).with_attr("cuda.cubin", image)
   target = tvm_tirx.target.Target("cuda", host="llvm")
   ex = tvm_tirx.compile(program, target=target)
   ex["wrapper"](x, y, 256)  # Given CUDA tensors x and y.

``T.cuda.launch(kernel, grid, block, args)`` accepts a scalar or a tuple
of one to three integer expressions for each of ``grid`` and ``block``.
The axes are x, y, z and missing axes default to 1. Here the tensor length
and the thread count are known only at execution time. They are ordinary
IR operands. Supply device pointers and scalar arguments in kernel ABI order.
For a kernel without parameters, omit ``args`` or pass ``()``.

For a 2D kernel, pass tuples and supply optional fields by keyword.
For example, if ``tile`` takes a pointer, width and height, a host function
with a stream handle can launch it as follows.

.. code-block:: python

   T.cuda.launch(
       "tile", (T.ceildiv(width, 16), T.ceildiv(height, 8)), (16, 8),
       (x.data, width, height), stream=stream, dynamic_smem_bytes=512,
   )

For a module written in TVMScript, declare the same attribute once for
all entry points. Both forms leave the input module reusable. The compiler
consumes the attribute before lowering host builtins. The CUDA driver
loads the image lazily on the first launch.

.. code-block:: python

   @I.ir_module
   class Program:
       I.module_attrs({"cuda.cubin": image})

       @T.function
       def main(x: T.Tensor((n,), T.float32), y: T.Tensor((n,), T.float32)):
           if n > 0:
               T.cuda.launch("add_one", T.ceildiv(n, 256), 256, (x.data, y.data, n))

   ex = tvm_tirx.compile(Program, target="cuda")
   ex(x, y)

Use ``Program.script(show_meta=True)`` to include the bytes in a round trip.
The default printer omits the binary payload. A module with a precompiled
image cannot also contain generated device kernels or external module
imports. Ordinary host/device programs without this attribute continue
to compile their device regions as usual.

To use multiple cubins, give each image a local symbol in ``cuda.cubin``.
For example, suppose two independently compiled images both export
``run(int* x)``. One adds one to each element and the other doubles it.
The following host function computes ``(x + 1) * 2`` in place.

.. code-block:: python

   images = {"inc": Path("inc.cubin").read_bytes(), "scale": Path("scale.cubin").read_bytes()}

   @I.ir_module
   class Pipeline:
       I.module_attrs({"cuda.cubin": images})

       @T.function
       def main(x: T.Tensor((32,), T.int32)):
           T.cuda.launch("inc.run", 1, 32, (x.data,))
           T.cuda.launch("scale.run", 1, 32, (x.data,))

   ex = tvm_tirx.compile(Pipeline, target="cuda")

Both components of ``"inc.run"`` are ASCII C identifiers. Lowering resolves
``inc`` at compile time and looks up ``run`` in that library at execution time.
With one image you can omit the prefix. With multiple images every launch
must specify one, even when the kernel names differ. A qualified launch
requires a matching entry in ``cuda.cubin`` at compile time. CUDA checks
the actual kernel name on first use.

On native 64-bit Linux, use a host-only wrapper. Pass temporary device
storage as a preallocated tensor argument. ``T.alloc_tensor`` requires
TIRx runtime workspace callbacks and is rejected for standalone wrappers.
The GPU must support each image that executes. An omitted stream defaults
to the current TVM-FFI stream for the device.

Both ``host="llvm"`` and ``host="c"`` use the same lowering. The generated
wrapper selects the device, resolves each kernel in the current context,
prepares the arguments and calls ``cuLaunchKernelEx``. Both backends emit
each referenced image once as read-only bytes in the host object. All entry
points share one lazily initialized CUDA library per image symbol. An unused
image is omitted. A failed initialization can be retried independently.
Module destructors release the initialized libraries on unload.
Keep the module alive until all work launched from it has finished.

Both paths use a native compiler driver for the final relocatable link.
The C path also needs the CUDA headers to compile the wrapper. The LLVM
path emits the host object directly.

The returned ``Executable`` holds a relocatable object. Accessing a function
links and loads a shared library on demand. ``export_library`` uses the same
linker defaults for TVM-FFI, the CUDA driver and cudart. Set ``CUDA_PATH``
to the toolkit root if nvcc is unavailable. Deployment requires no TIRx
runtime. To save either artifact, use the usual export methods.

.. code-block:: python

   ex.export_library("wrapper.so")
   ex.mod.write_to_file("wrapper.o")

Use the exported object for native linking or load its bytes with TVM-FFI
ORC when the CUDA libraries are already visible to the process.

Checked CUDA calls
------------------

In a standalone wrapper, use ``T.cuda.driver_call`` for functions returning
``CUresult`` and ``T.cuda.runtime_call`` for functions returning ``cudaError_t``.
For example, these statements select the device and initialize the driver.

.. code-block:: python

   T.evaluate(T.cuda.driver_call("cuInit", 0))
   T.evaluate(T.cuda.runtime_call("cudaSetDevice", 0))

``LowerCUDAHostLaunch(cubin)`` expands each checked statement into one
external C call and a branch on its status. Failure raises a TVM-FFI error
with the API name and CUDA error string. For functions returning data or
calls whose status the wrapper handles itself, use ``T.call_extern``.

Standalone CUDA C++ export
--------------------------

The CUDA-specific C++ exporter can also build a shared library on Linux.

.. code-block:: python

   from tvm_tirx.backend.cuda import build_cuda_host

   target = tvm_tirx.target.Target("cuda", host="cuda_host")
   host = tvm_tirx.compile(wrapper, target=target).mod
   library_path = build_cuda_host(host, cubin=image)

Copy the shared library to the deployment machine as ``wrapper.so`` and load it
with TVM-FFI:

.. code-block:: python

   import tvm_ffi

   module = tvm_ffi.load_module("./wrapper.so")
   module["wrapper"](x, y)

The generated wrapper embeds the cubin, packs arguments and calls
``cuLaunchKernelEx`` directly. Deployment requires TVM-FFI, the CUDA driver,
cudart and the system C++ runtime. TIRx and the CUDA development headers
are build-time dependencies. The wrapper resolves its kernels and computes
launch parameters without a TIRx CUDA module or a separate metadata file.

For in-process use, ``jit_cuda_host(host, cubin=image)`` also loads the
compiled library. For programs that already carry device imports, omit
``cubin`` to embed the imported images instead.
