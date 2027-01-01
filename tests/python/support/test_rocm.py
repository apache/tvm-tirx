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
"""Device library lookup across ROCm releases."""

from pathlib import Path

import pytest

from tvm_tirx.support.rocm import callback_rocm_bitcode_path

_COMMON = (
    "ocml",
    "oclc_finite_only_off",
    "oclc_finite_only_on",
    "oclc_isa_version_900",
    "oclc_unsafe_math_off",
    "oclc_unsafe_math_on",
    "oclc_wavefrontsize64_on",
    "oclc_abi_version_500",
)
_REMOVED_IN_7_14 = (
    "oclc_daz_opt_on",
    "oclc_daz_opt_off",
    "oclc_correctly_rounded_sqrt_on",
    "oclc_correctly_rounded_sqrt_off",
)


def _install(rocm_path, subdir, names):
    bitcode_dir = rocm_path / subdir
    bitcode_dir.mkdir(parents=True)
    for name in names:
        (bitcode_dir / f"{name}.bc").touch()


@pytest.mark.parametrize(
    "subdir, names",
    [
        ("amdgcn/bitcode", _COMMON + _REMOVED_IN_7_14),
        ("lib/llvm/amdgcn/bitcode", _COMMON),
    ],
    ids=["before-7.14", "since-7.14"],
)
def test_bitcode_path(tmp_path, monkeypatch, subdir, names):
    _install(tmp_path, subdir, names)
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    assert {Path(path).stem for path in callback_rocm_bitcode_path()} == set(names)


def test_missing_bitcode_raises(tmp_path, monkeypatch):
    _install(tmp_path, "lib/llvm/amdgcn/bitcode", _COMMON[1:])
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="could not find bitcode ocml"):
        callback_rocm_bitcode_path()
