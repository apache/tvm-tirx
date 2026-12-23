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
"""Tests for out-of-tree ``tvm_tirx.backend`` namespace path extension."""

from __future__ import annotations

import importlib
import os
import sys

import tvm_tirx.backend as backend_pkg
from tvm_tirx.backend import _extend_backend_namespace_path


def test_backend_namespace_discovers_out_of_tree_sys_path(tmp_path, monkeypatch):
    """Out-of-tree backends in a separate sys.path root resolve under tvm_tirx.backend."""
    plugin_root = tmp_path / "external_plugin"
    plugin_pkg = plugin_root / "tvm_tirx" / "backend" / "fake_oot_backend"
    plugin_pkg.mkdir(parents=True)
    (plugin_pkg / "__init__.py").write_text("PLUGIN_MARKER = 'loaded'\n", encoding="utf-8")

    monkeypatch.syspath_prepend(str(plugin_root))
    extended = _extend_backend_namespace_path(list(backend_pkg.__path__))
    monkeypatch.setattr(backend_pkg, "__path__", extended)
    importlib.invalidate_caches()
    try:
        mod = importlib.import_module("tvm_tirx.backend.fake_oot_backend")
        assert mod.PLUGIN_MARKER == "loaded"
    finally:
        sys.modules.pop("tvm_tirx.backend.fake_oot_backend", None)
        if hasattr(backend_pkg, "fake_oot_backend"):
            delattr(backend_pkg, "fake_oot_backend")


def test_extend_backend_namespace_path_deduplicates_and_skips_invalid(tmp_path, monkeypatch):
    """Duplicate, symlinked, empty, and non-directory sys.path entries are handled safely."""
    real_root = tmp_path / "real_root"
    (real_root / "tvm_tirx" / "backend").mkdir(parents=True)
    empty_root = tmp_path / "no_backend_here"
    empty_root.mkdir()
    not_a_dir = tmp_path / "not_a_dir.zip"
    not_a_dir.write_text("", encoding="utf-8")

    entries = ["", str(not_a_dir), str(empty_root), str(real_root), str(real_root)]
    link_root = tmp_path / "link_root"
    try:
        link_root.symlink_to(real_root, target_is_directory=True)
    except OSError:
        pass
    else:
        entries.insert(4, str(link_root))

    monkeypatch.setattr(sys, "path", entries)
    base_dir = str(tmp_path / "base_backend")
    os.makedirs(base_dir, exist_ok=True)
    result = _extend_backend_namespace_path([base_dir])

    real_paths = [os.path.realpath(p) for p in result]
    assert len(real_paths) == 2
    assert os.path.realpath(base_dir) == real_paths[0]
    assert os.path.realpath(real_root / "tvm_tirx" / "backend") == real_paths[1]
