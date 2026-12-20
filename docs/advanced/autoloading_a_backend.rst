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

Autoloading a Backend
=====================

A backend extends TIRx by registering capabilities such as new IR operators
or support for a device. With autoload enabled, TIRx runs the backend's
registration code when you import ``tvm_tirx``. This lets you ship a backend
as a separate Python package without asking users to import it explicitly.

Let's see how this works with the
`foo example <https://github.com/apache/tvm-tirx/tree/main/examples/autoload_backend>`_,
packaged as ``tvm_foo``. We'll give it a single function, ``foo.hello``, and register it
with TVM FFI. That gives us a simple way to check whether autoload worked:
after importing ``tvm_tirx``, we should be able to look up ``foo.hello`` by name.

We start in ``python/tvm_foo/__init__.py``, where we wrap the registration code in
a function that TIRx can call without arguments.

.. literalinclude:: ../../examples/autoload_backend/python/tvm_foo/__init__.py
   :language: python
   :start-at: def register_backend

We can now call ``register_backend()`` ourselves, but how will TIRx know
to call it? When we import ``tvm_tirx``, it looks for installed entry points
in the ``tvm_tirx.backends`` group. We can point it to our function by adding
these lines to the package's ``pyproject.toml``.

.. literalinclude:: ../../examples/autoload_backend/pyproject.toml
   :language: toml
   :start-at: [project.entry-points

With TIRx installed in the project environment, we can install the example
and run it from the repository root.

.. code-block:: bash

    uv pip install ./examples/autoload_backend
    uv run --no-sync python examples/autoload_backend/run_example.py

The script prints ``Hello from foo`` without importing ``tvm_foo`` itself.

.. literalinclude:: ../../examples/autoload_backend/run_example.py
   :language: python
   :start-at: import tvm_ffi

Autoload is enabled by default. To disable it, set
``TVM_TIRX_DEVICE_BACKEND_AUTOLOAD=0`` before importing ``tvm_tirx``.
