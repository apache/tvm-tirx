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

import pytest

import tvm_tirx
import tvm_tirx.testing


def test_cast():
    analyzer = tvm_tirx.sym.Analyzer()
    x = tvm_tirx.tirx.Var("x", "int8")
    m = analyzer.modular_set((x * 3).astype("int32"))
    assert m.coeff == 3
    assert m.base == 0
    m = analyzer.modular_set((x * 3 + 1).astype("float32").astype("int32"))
    assert m.coeff == 3
    assert m.base == 1


def test_add_sub():
    analyzer = tvm_tirx.sym.Analyzer()
    analyzer_context = tvm_tirx.sym.ConstraintContext()
    x, y = tvm_tirx.tirx.Var("x", "int64"), tvm_tirx.tirx.Var("y", "int64")
    m = analyzer.modular_set(x * 6 + y * 4)
    assert m.coeff == 2
    assert m.base == 0

    analyzer_context.append(tvm_tirx.sym.BindingConstraint(y, x * 4 + 1))
    analyzer.sync_constraint_context(analyzer_context)
    m = analyzer.modular_set(1 - y)
    assert m.coeff == 4
    assert m.base == 0


def test_mul():
    analyzer = tvm_tirx.sym.Analyzer()
    x, y = tvm_tirx.tirx.Var("x", "int32"), tvm_tirx.tirx.Var("y", "int32")
    m = analyzer.modular_set((x * 4 + 2) * (y * 6 + 1))
    assert m.coeff == 4
    assert m.base == 2


def test_shift_left():
    analyzer = tvm_tirx.sym.Analyzer()
    x = tvm_tirx.tirx.Var("x", "int32")
    m = analyzer.modular_set((x * 4 + 2) << 2)
    assert m.coeff == 16
    assert m.base == 8


def test_floormod():
    analyzer = tvm_tirx.sym.Analyzer()
    x, y = tvm_tirx.tirx.Var("x", "int32"), tvm_tirx.tirx.Var("y", "int32")
    m = analyzer.modular_set(tvm_tirx.tirx.floormod(x * 128 + y * 4, 256))
    assert m.coeff == 4
    assert m.base == 0


def test_div_shift():
    analyzer = tvm_tirx.sym.Analyzer()
    analyzer_context = tvm_tirx.sym.ConstraintContext()
    x = tvm_tirx.tirx.Var("x", "int32")
    # not sure if x is non-negative
    tdiv = tvm_tirx.tirx.truncdiv
    m = analyzer.modular_set(tdiv(x * 4 + 2, 2))
    assert m.coeff == 1
    assert m.base == 0
    # right shift always round down so it is fine
    m = analyzer.modular_set((x * 4 + 2) >> 1)
    assert m.coeff == 2
    assert m.base == 1
    fld = tvm_tirx.tirx.floordiv
    m = analyzer.modular_set(fld(x * 4 + 2, 2))
    assert m.coeff == 2
    assert m.base == 1
    # x is non-negative
    analyzer_context.append(tvm_tirx.sym.PredicateConstraint(x >= 0))
    analyzer_context.append(tvm_tirx.sym.PredicateConstraint(x <= 100))
    analyzer.sync_constraint_context(analyzer_context)
    m = analyzer.modular_set(tdiv(x * 4 + 2, 2))
    assert m.coeff == 2
    assert m.base == 1


def test_mod():
    analyzer = tvm_tirx.sym.Analyzer()
    analyzer_context = tvm_tirx.sym.ConstraintContext()
    x = tvm_tirx.tirx.Var("x", "int32")
    tmod = tvm_tirx.tirx.truncmod
    fmod = tvm_tirx.tirx.floormod
    # not sure if x is non-negative
    m = analyzer.modular_set(tmod(x * 4 + 1, 4))
    assert m.coeff == 1
    assert m.base == 0
    # no need to be positive if base == 0
    m = analyzer.modular_set(tmod(x * 4, 4))
    assert m.coeff == 4
    assert m.base == 0
    # floor mod tests
    m = analyzer.modular_set(fmod(x * 4 + 3, 2))
    assert m.coeff == 2
    assert m.base == 1
    m = analyzer.modular_set(fmod(x * 4 + 3, 8))
    assert m.coeff == 4
    assert m.base == 3
    # x is non-negative
    analyzer_context.append(tvm_tirx.sym.PredicateConstraint(x >= 0))
    analyzer_context.append(tvm_tirx.sym.PredicateConstraint(x <= 100))
    analyzer.sync_constraint_context(analyzer_context)
    m = analyzer.modular_set(tmod(x * 4 + 3, 2))
    assert m.coeff == 2
    assert m.base == 1


def test_min_max_select():
    analyzer = tvm_tirx.sym.Analyzer()
    x, y = tvm_tirx.tirx.Var("x", "int32"), tvm_tirx.tirx.Var("y", "int32")
    m = analyzer.modular_set(tvm_tirx.tirx.min(x * 3, y * 9))
    assert m.coeff == 3
    assert m.base == 0

    m = analyzer.modular_set(tvm_tirx.tirx.max(x * 3 + 1, y * 9 + 4))
    assert m.coeff == 3
    assert m.base == 1

    m = analyzer.modular_set(tvm_tirx.tirx.Select(x > 0, x * 3 + 1, y * 9 + 2))
    assert m.coeff == 1
    assert m.base == 0


def test_mix_index():
    a = tvm_tirx.tirx.Var("a", "int32")
    b = tvm_tirx.tirx.Var("b", "int32")
    analyzer = tvm_tirx.sym.Analyzer()
    tdiv = tvm_tirx.tirx.truncdiv
    m = analyzer.modular_set(a * 4 + b * 6 + 7)
    assert m.coeff == 2
    assert m.base == 1

    m = analyzer.modular_set((a * 4 + 1) * (b * 8 + 3))
    assert m.coeff == 4
    assert m.base == 3

    m = analyzer.modular_set(tdiv(a * 4 + 1, b * 8 + 3))
    assert m.coeff == 1
    assert m.base == 0

    m = analyzer.modular_set((a * 4 + 1) * tdiv(b * 8, 4))
    assert m.coeff == 2
    assert m.base == 0

    m = analyzer.modular_set((a * 12 + 1) - (b * 3 * 7 + 2))
    assert m.coeff == 3
    assert m.base == 2

    m = analyzer.modular_set(a * 12 + tvm_tirx.tirx.min(b * 3 * 7, 2))
    assert m.coeff == 1
    assert m.base == 0


def test_constraint_scope():
    a = tvm_tirx.tirx.Var("a", "int32")
    b = tvm_tirx.tirx.Var("b", "int32")
    analyzer = tvm_tirx.sym.Analyzer()
    analyzer_context = tvm_tirx.sym.ConstraintContext()
    tmod = tvm_tirx.tirx.truncmod

    parent_context_1 = analyzer_context
    analyzer_context = analyzer_context.snapshot()
    analyzer_context.append(tvm_tirx.sym.PredicateConstraint(tmod(b, 4) == 2))
    analyzer.sync_constraint_context(analyzer_context)
    try:
        m = analyzer.modular_set(b + 1)
        assert m.coeff == 4
        assert m.base == 3
        parent_context_4 = analyzer_context
        analyzer_context = analyzer_context.snapshot()
        analyzer_context.append(tvm_tirx.sym.PredicateConstraint(tmod(a, 2) == 1))
        analyzer.sync_constraint_context(analyzer_context)
        try:
            m = analyzer.modular_set(b + a * 2)
            assert m.coeff == 4
            assert m.base == 0
        finally:
            analyzer_context = parent_context_4
            analyzer.sync_constraint_context(analyzer_context)
        m = analyzer.modular_set(b + a * 2)
        assert m.coeff == 2
        assert m.base == 0
    finally:
        analyzer_context = parent_context_1
        analyzer.sync_constraint_context(analyzer_context)

    m = analyzer.modular_set(b + 1)
    assert m.coeff == 1
    assert m.base == 0


def test_intersect():
    a = tvm_tirx.tirx.Var("a", "int32")
    analyzer = tvm_tirx.sym.Analyzer()
    analyzer_context = tvm_tirx.sym.ConstraintContext()
    tmod = tvm_tirx.tirx.truncmod
    parent_context_2 = analyzer_context
    analyzer_context = analyzer_context.snapshot()
    analyzer_context.append(tvm_tirx.sym.PredicateConstraint(tmod(a, 4) == 1))
    analyzer.sync_constraint_context(analyzer_context)
    try:
        parent_context_5 = analyzer_context
        analyzer_context = analyzer_context.snapshot()
        analyzer_context.append(tvm_tirx.sym.PredicateConstraint(tmod(a, 3) == 1))
        analyzer.sync_constraint_context(analyzer_context)
        try:
            m = analyzer.modular_set(a)
            assert m.coeff == 12
            assert m.base == 1
        finally:
            analyzer_context = parent_context_5
            analyzer.sync_constraint_context(analyzer_context)
    finally:
        analyzer_context = parent_context_2
        analyzer.sync_constraint_context(analyzer_context)

    parent_context_3 = analyzer_context
    analyzer_context = analyzer_context.snapshot()
    analyzer_context.append(tvm_tirx.sym.PredicateConstraint(tmod(a, 3) == 2))
    analyzer.sync_constraint_context(analyzer_context)
    try:
        parent_context_6 = analyzer_context
        analyzer_context = analyzer_context.snapshot()
        analyzer_context.append(tvm_tirx.sym.PredicateConstraint(tmod(a, 5) == 3))
        analyzer.sync_constraint_context(analyzer_context)
        try:
            parent_context_7 = analyzer_context
            analyzer_context = analyzer_context.snapshot()
            analyzer_context.append(tvm_tirx.sym.PredicateConstraint(tmod(a, 7) == 2))
            analyzer.sync_constraint_context(analyzer_context)
            try:
                m = analyzer.modular_set(a)
                assert m.coeff == 105
                assert m.base == 23
            finally:
                analyzer_context = parent_context_7
                analyzer.sync_constraint_context(analyzer_context)
        finally:
            analyzer_context = parent_context_6
            analyzer.sync_constraint_context(analyzer_context)
    finally:
        analyzer_context = parent_context_3
        analyzer.sync_constraint_context(analyzer_context)


def test_let():
    analyzer = tvm_tirx.sym.Analyzer()
    x = tvm_tirx.tirx.Var("x", "int32")
    y = tvm_tirx.tirx.Var("y", "int32")
    m = analyzer.modular_set(tvm_tirx.tirx.Let(x, y * 10, x + 1))
    assert m.coeff == 10
    assert m.base == 1


def test_bitwise_and():
    analyzer = tvm_tirx.sym.Analyzer()
    x = tvm_tirx.tirx.Var("x", "int32")
    y = tvm_tirx.tirx.Var("y", "int32")

    # RHS of bitwise_and is 2^p - 1
    m = analyzer.modular_set((x * 16 + y * 4) & 31)
    assert m.coeff == 4
    assert m.base == 0

    # arbitrary RHS
    m = analyzer.modular_set((x * 16 + y * 4) & 17)
    assert m.coeff == 1
    assert m.base == 0


@pytest.mark.parametrize(
    "dtype, mask, expected_coeff, expected_base",
    [
        ("uint32", 2684354511, 1, 0),
        ("int32", (1 << 31) - 1, 4, 2),
        ("uint32", (1 << 32) - 1, 4, 2),
        ("int64", (1 << 62) - 1, 4, 2),
        ("int64", (1 << 63) - 1, 1, 0),
        ("int64", -1, 1, 0),
    ],
)
def test_bitwise_and_large_mask(dtype, mask, expected_coeff, expected_base):
    analyzer = tvm_tirx.sym.Analyzer()
    x = tvm_tirx.tirx.Var("x", dtype)
    m = analyzer.modular_set((x * 4 + 2) & tvm_tirx.tirx.const(mask, dtype))
    assert m.coeff == expected_coeff
    assert m.base == expected_base


def test_wrapping_cast():
    analyzer = tvm_tirx.sym.Analyzer()
    x = tvm_tirx.tirx.Var("x", "int32")
    # -11 as a uint32 is 2 ** 32 - 11, which is 1 modulo 4 but not modulo 12.
    result = analyzer.modular_set((x * 12 + 1).astype("uint32"))
    assert (result.coeff, result.base) == (4, 1)


if __name__ == "__main__":
    tvm_tirx.testing.main()
