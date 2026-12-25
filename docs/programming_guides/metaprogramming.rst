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

Metaprogramming
===============

Metaprogramming means writing code that constructs or specializes other code.
In TIRx, ordinary Python functions can generate kernel definitions, inline
helpers can insert reusable statements, and compile-time parameters can
produce specialized kernels. These choices determine the program before it
runs on the GPU; runtime parameters supply data to the resulting program.

This guide covers Python kernel generators, reusable ``@T.inline`` code,
``@T.jit`` specialization and runtime dispatch among compiled variants.

To define and specialize kernels using these techniques, start with the
following imports:

.. literalinclude:: ../../examples/programming_guides/metaprogramming.py
   :language: python
   :start-after: # [imports.begin]
   :end-at: from tvm_tirx.script import tirx as T

Parameterizing Kernels with Captured Values
-------------------------------------------

A Python function can build kernels. The inner ``@T.function`` can read any
value from the enclosing Python scope, such as a shape variable, a dtype, a
constant, or a launch size. Each call to the outer function produces a new
kernel with those values filled in:

.. literalinclude:: ../../examples/programming_guides/metaprogramming.py
   :language: python
   :start-after: # [generator.begin]
   :end-before: # [generator.end]

The parser reads ``n``, ``dtype``, ``value``, and ``block`` from the enclosing
scope when it parses ``add``. In ``add_two_f16``, the tensors have element type
``T.float16``, the constant becomes ``T.float16(2.0)``, and each block has 128
threads. ``n`` stays a symbolic dimension, so the kernel still accepts tensors
of any length. The script prints:

.. code-block:: text

    tensor([ 2.,  3.,  4.,  5.,  6.,  7.,  8.,  9., 10., 11.], device='cuda:0',
           dtype=torch.float16)

Calling ``make_add(T.float32, 1)`` instead produces a separate float32 kernel
from the same definition. The parser needs the function's source code, so
define kernel generators in a Python file rather than in an interactive
session that has no source to read.

.. _cuda-inline-functions:

Reusable Code Fragments
-----------------------

Kernels often repeat the same few statements. A function marked with
``@T.inline`` holds such a fragment, and a kernel calls it like a regular
function. In the following kernel, each thread handles two neighboring
elements and calls ``add_one_if_valid`` once for each:

.. literalinclude:: ../../examples/programming_guides/metaprogramming.py
   :language: python
   :start-after: # [inline.begin]
   :end-before: # [inline.end]

During parsing, TVMScript expands each ``add_one_if_valid(...)`` call into the
helper's statements, with the arguments substituted. The body of
``add_one_pairs`` is therefore equivalent to:

.. code-block:: python

    i = (T.cuda.block_idx("x") * 256 + T.cuda.thread_idx("x")) * 2
    if i < n:
        B[i] = A[i] + 1
    if i + 1 < n:
        B[i + 1] = A[i + 1] + 1

No function call remains in the compiled kernel, and other kernels can call
``add_one_if_valid`` in the same way.

Compile-Time Specialization
---------------------------

A symbolic dimension such as ``n`` varies at runtime. When a size should
instead be fixed before compilation, ``@T.jit`` lets us declare it as a
``T.constexpr`` parameter and set it later through ``.specialize(...)``:

.. literalinclude:: ../../examples/programming_guides/metaprogramming.py
   :language: python
   :start-after: # [jit.begin]
   :end-before: # [jit.end]

Unlike ``@T.function``, which parses its definition immediately, ``@T.jit``
waits until ``.specialize`` supplies the constexpr values. ``add_one_256`` is
an ordinary TIRx function with 256 fixed in its parameter types, launch
configuration, and bounds check, and it compiles with ``tvm_tirx.compile`` like
any other function. The annotations refer to ``N`` before it has a value, which
is why the file starts with ``from __future__ import annotations``.

Selecting a Specialization at Runtime
-------------------------------------

Use ``.dispatch`` to compile a finite set of implementations behind one host
entry. The following example supports two element types and two lengths. It
builds all four variants ahead of time. Each supported length is a multiple
of the block size, so the kernel needs no tail check.

.. literalinclude:: ../../examples/programming_guides/metaprogramming.py
   :language: python
   :start-after: # [dispatch.begin]
   :end-before: # [dispatch.end]

The host distinguishes these variants by the dtype and length of ``x``.
It checks ``y`` against the selected signature before launching. Dimensions
that stay symbolic across all variants can still vary at runtime.

The signatures must differ in observable tensor dtypes or constant dimensions.
For example, two tile sizes with identical signatures are ambiguous. Supply
a policy using local dispatch in that case.

For a large set of choices, keep dimensions symbolic when the code does
not depend on their exact values. Each combination of constexpr arguments
still builds a body. Within one ``.dispatch`` call the frontend can reuse the
parsed template across combinations.

In the example above the host checks the common tensor requirements once
per selected dtype, including that the lengths of ``x`` and ``y`` agree. Each
kernel still sees a constant length. This sharing applies to compact,
fixed-shape signatures when all varying dimensions match selection keys.
Symbolic dimensions and explicit layouts use per-case binding.

Local Dispatch
~~~~~~~~~~~~~~

Use ``with T.dispatch(selector, cases) as value`` to specialize part of a host
function. The selector is evaluated once when control reaches the region.
The frontend builds one body per case with a constant bound to ``value``.
A matching branch runs once and control continues after the region.
An unsupported key raises a ``ValueError``.

.. literalinclude:: ../../examples/programming_guides/metaprogramming.py
   :language: python
   :start-after: # [local-dispatch.begin]
   :end-before: # [local-dispatch.end]

Here ``sizes[dt]`` is a Python lookup during construction. The float32 branch
only builds the length-128 specialization. The same three cases can also
be written as a table.

.. code-block:: python

   pairs = [(T.float16, 64), (T.float16, 128), (T.float32, 128)]
   with T.dispatch((x.dtype, x.shape[-1]), pairs) as (dt, size):
       add_one(x, y, DT=dt, N=size)

Separate independent choices into successive local regions to avoid
building their cross product. Use ordinary ``if`` statements to express
ranges or a generic fallback. Duplicate cases are rejected during construction.

``T.TensorView`` borrows a tensor descriptor at a public host entry. It exposes
``dtype`` for selection, ``ndim``, and constant-axis indexing of ``shape`` and
explicit ``strides``. The typed template provides the element access contract.
A call supplies runtime arguments positionally and constexpr values by keyword.
The host checks the signature and binds the existing storage without copying it.
Descriptor and selection checks remain active with ``tirx.disable_assert``.
Accessing a missing axis or an absent explicit stride raises a ``ValueError``
when the access is evaluated. Use ``T.if_then_else`` or a statement-level
``if`` to guard an access that depends on the rank.
The initial implementation inlines void templates with byte-addressable tensor
elements and scalar or pointer arguments. Function-level attributes requiring
a separate call boundary are unsupported.
