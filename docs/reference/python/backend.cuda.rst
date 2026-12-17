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
   build_cuda_host_object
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
   def wrapper(x: T.Tensor((n,), T.float32), y: T.Tensor((n,), T.float32)):
       if n > 0:
           T.cuda.launch("add_one", (x, y, n), grid=T.ceildiv(n, 256), block=256)

   image = Path("add_one.cubin").read_bytes()
   program = tvm_tirx.IRModule.from_expr(wrapper).with_attr("cuda.cubin", image)
   target = tvm_tirx.target.Target("cuda", host="llvm")
   ex = tvm_tirx.compile(program, target=target)
   ex["wrapper"](x, y)  # Given CUDA tensors x and y.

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
               T.cuda.launch("add_one", (x, y, n), grid=T.ceildiv(n, 256), block=256)

   ex = tvm_tirx.compile(Program, target="cuda")
   ex(x, y)

Use ``Program.script(show_meta=True)`` to include the bytes in a round trip.
The default printer omits the binary payload. A module with a precompiled
image cannot also contain generated device kernels or external module
imports. Ordinary host/device programs without this attribute continue
to compile their device regions as usual.

For a compact global tensor with a zero-origin layout, passing ``x`` is
equivalent to passing ``x.data``. A region or a noncompact layout needs an
explicit pointer and any strides expected by the kernel. Scalar arguments
keep their types. Here ``n`` is declared as ``int32`` to match the kernel's
``int`` parameter. The compiler does not infer a signature from the cubin.

Inline fields go through the same validation as ``T.cuda.LaunchConfig``.
To reuse settings, pass a configuration in place of the inline fields.
The following host function reuses the same grid and block for two launches.

.. code-block:: python

   config = T.cuda.LaunchConfig(grid=1, block=1)

   @T.function
   def twice():
       T.cuda.launch("ping", config=config)
       T.cuda.launch("ping", config=config)

On native 64-bit Linux, use a host-only wrapper and one cubin containing one
or more kernels. The GPU must support the image. Pass arguments in kernel
ABI order, using the exact widths declared by the kernel. The wrapper
supports an empty argument tuple, device pointers, signed and unsigned
8-, 16-, 32- and 64-bit integers, FP16, BF16, FP32 and FP64.

Each launch can set a three-dimensional grid and block, a stream and a
dynamic shared memory size in bytes. The grid and block dimensions must be
positive. A block can contain at most 1024 threads, including when its
dimensions are computed at run time.

* Omit ``stream`` to use the current TVM-FFI stream for the device.
* Pass ``stream=T.cuda.default_stream()`` to select CUDA's null stream.
* Pass a stream handle to enqueue work on that stream.

When static and dynamic shared memory together exceed the default limit,
the wrapper checks the device's opt-in limit and configures the function
before launching it.

Both ``host="llvm"`` and ``host="c"`` use the same lowering. At each
``T.cuda.launch`` site, the C++ pass packs the variable-length argument
list into a CUDA ``void**`` array, checks launch dimensions and instantiates
a TVMScript function with fresh local variables. The template resolves the
kernel in the current context, selects the stream, configures shared memory,
fills in ``CUlaunchConfig`` and calls ``cuLaunchKernelEx``. The pass expands
the template's checked CUDA calls just like those in user code.

The compiler caches the launch template and unload callback in the
current process. A fresh TVMScript builder frame constructs the loader
for each image, so the cache never retains the supplied cubin.

Both backends emit the cubin as read-only bytes in the host object.
All launch sites in a module share one lazily initialized CUDA library.
A failed initialization can be retried. The module destructor releases
the library on unload.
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

For callers that need the raw bytes directly, the existing
``build_cuda_host_object(wrapper, cubin=image, target=target)`` helper
shares the same pipeline. You can load the bytes through TVM-FFI ORC
when the required libraries are already visible to the process.

Checked CUDA calls
------------------

In a standalone host function, use ``T.cuda.driver`` for CUDA Driver APIs
returning ``CUresult`` and ``T.cuda.runtime`` for CUDA Runtime APIs returning
``cudaError_t``. Both builders emit a checked statement. If the first
argument is an output pointer to a 32-bit integer or an opaque handle,
use ``out="int32"`` or ``out="handle"`` and supply the remaining arguments.
The builder allocates a host stack slot and returns a read of that slot.
If no function in the module launches a named kernel, omit ``cuda.cubin``.
The resulting object needs no library loader or destructor.

.. code-block:: python

   @T.function
   def device_count() -> T.int32:
       return T.cuda.runtime("cudaGetDeviceCount", out="int32")

   query = tvm_tirx.compile(device_count, target="cuda")
   count = query["device_count"]()

Checked calls also compose with launches. For example, a host function
can select a device by ordinal before launching a kernel without arguments.

.. code-block:: python

   @T.function
   def run_on(ordinal: T.int32):
       T.cuda.driver("cuInit", 0)
       device = T.cuda.driver("cuDeviceGet", ordinal, out="int32")
       T.cuda.runtime("cudaSetDevice", device)
       T.cuda.launch("ping", grid=1, block=1)

For other signatures, pass every argument explicitly, including any output
pointers. The lower-level forms ``T.evaluate(T.cuda.driver_call(...))``
and ``T.evaluate(T.cuda.runtime_call(...))`` remain available.

``LowerCUDAHostLaunch`` expands each checked statement into one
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
