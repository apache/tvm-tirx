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
with C linkage. The wrapper can compute the grid from a tensor's shape:

.. code-block:: python

   from pathlib import Path

   import tvm_tirx
   from tvm_tirx.backend.cuda import build_cuda_host_object
   from tvm_tirx.script import tirx as T

   n = T.dynamic("n")

   @T.function
   def wrapper(x: T.Tensor((n,), T.float32), y: T.Tensor((n,), T.float32)):
       if n > 0:
           T.cuda.launch(
               "add_one", (x.data, y.data, T.Cast("int32", n)),
               T.cuda.LaunchConfig(grid=T.ceildiv(n, 256), block=256),
           )

   image = Path("add_one.cubin").read_bytes()
   target = tvm_tirx.target.Target("cuda", host="llvm")
   obj = build_cuda_host_object(wrapper, cubin=image, target=target)
   Path("wrapper.o").write_bytes(obj)

On native 64-bit Linux, use a host-only wrapper and one cubin containing one
or more kernels. Match the order and types of pointers and scalar arguments
to each kernel's signature. The GPU must support the image. Each launch can
set its own grid, block, stream and dynamic shared memory. An omitted stream
defaults to the current TVM-FFI stream for the device.

Both ``host="llvm"`` and ``host="c"`` use the same lowering. The generated
wrapper selects the device, resolves each kernel in the current context,
prepares the arguments and calls ``cuLaunchKernelEx``. Both backends emit
the cubin as read-only bytes in the host object. All launch sites in a
module share one lazily initialized CUDA library. A failed initialization
can be retried. The module destructor releases the library on unload.
Keep the module alive until all work launched from it has finished.

Both paths use a native compiler driver for the final relocatable link.
The C path also needs the CUDA headers to compile the wrapper. The LLVM
path emits the host object directly.

Link the object into a shared library with TVM-FFI, the CUDA driver and
cudart. Deployment requires no TIRx runtime. For in-process execution with
those libraries visible to the process, use TVM-FFI ORC.

.. code-block:: python

   import tvm_ffi_orcjit

   module = tvm_ffi_orcjit.default_session().load_module(obj)
   module["wrapper"](x, y)  # Given CUDA tensors x and y.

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
