<!--- Licensed to the Apache Software Foundation (ASF) under one -->
<!--- or more contributor license agreements.  See the NOTICE file -->
<!--- distributed with this work for additional information -->
<!--- regarding copyright ownership.  The ASF licenses this file -->
<!--- to you under the Apache License, Version 2.0 (the -->
<!--- "License"); you may not use this file except in compliance -->
<!--- with the License.  You may obtain a copy of the License at -->

<!---   http://www.apache.org/licenses/LICENSE-2.0 -->

<!--- Unless required by applicable law or agreed to in writing, -->
<!--- software distributed under the License is distributed on an -->
<!--- "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY -->
<!--- KIND, either express or implied.  See the License for the -->
<!--- specific language governing permissions and limitations -->
<!--- under the License. -->

# Autoloading an out-of-tree backend

From the repository root, with TIRx installed in the project virtual
environment, install the example and run it.

```bash
uv pip install ./examples/autoload_backend
uv run --no-sync python examples/autoload_backend/run_example.py
```

The script prints `Hello from foo`. Importing `tvm_tirx` calls the entry
point declared in `pyproject.toml`, so the script never imports `tvm_foo`
itself. Run `uv pip uninstall tvm-foo` to remove the example.
