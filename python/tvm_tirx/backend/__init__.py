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
"""Backend-owned Python modules and load hooks."""

from __future__ import annotations

import os
import sys
from pkgutil import extend_path


def _extend_backend_namespace_path(path: list[str]) -> list[str]:
    """Append out-of-tree ``tvm_tirx/backend`` directories found on ``sys.path``.

    ``pkgutil.extend_path`` only inspects the parent ``tvm_tirx.__path__``; because
    top-level ``tvm_tirx`` is not a namespace package, plugins installed in a
    different directory (e.g. editable installs or separate site-packages) would
    otherwise be invisible to ``tvm_tirx.backend.<vendor>`` imports.
    """
    out = list(path)
    seen = {os.path.realpath(p) for p in out}
    for entry in sys.path:
        if not isinstance(entry, str) or not entry:
            continue
        candidate = os.path.join(entry, "tvm_tirx", "backend")
        if os.path.isdir(candidate):
            real = os.path.realpath(candidate)
            if real not in seen:
                seen.add(real)
                out.append(candidate)
    return out


__path__ = _extend_backend_namespace_path(
    extend_path(__path__, __name__)  # type: ignore[name-defined]
)

from .loader import is_loaded, load  # noqa: E402

__all__ = ["is_loaded", "load"]
