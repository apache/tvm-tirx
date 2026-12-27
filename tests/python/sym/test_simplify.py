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
import tvm_tirx.ir
import tvm_tirx.testing
from tvm_tirx import tirx


def test_simplify_reshape_flattened_index():
    ana = tvm_tirx.sym.Analyzer()
    ana_context = tvm_tirx.sym.ConstraintContext()

    i0 = tirx.Var("i0", "int64")
    i1 = tirx.Var("i1", "int64")
    ana_context.append(tvm_tirx.sym.RangeConstraint(i0, tvm_tirx.ir.Range(0, 8)))
    ana.sync_constraint_context(ana_context)
    ana_context.append(tvm_tirx.sym.RangeConstraint(i1, tvm_tirx.ir.Range(0, 3)))
    ana.sync_constraint_context(ana_context)

    i_flattened = i0 * 3 + i1
    tvm_tirx.ir.assert_structural_equal(
        ana.simplify((i_flattened) // 12 * 12 + (i_flattened) % 12 // 4 * 4 + (i_flattened) % 4),
        i_flattened,
    )


_dtype_params = (
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "float32",
    "float64",
)


@pytest.fixture(params=_dtype_params, scope="session")
def dtype(request):
    return request.param


def test_can_prove_self_identity(dtype):
    ana = tvm_tirx.sym.Analyzer()

    n = tirx.Var("n", dtype)
    assert ana.can_prove(n == n)


def test_can_prove_self_equal_to_self(dtype):
    ana = tvm_tirx.sym.Analyzer()

    n = tirx.Var("n", dtype)
    assert ana.can_prove_equal(n, n)


def test_simplify_symbolic_comparison():
    ana = tvm_tirx.sym.Analyzer()
    ana_context = tvm_tirx.sym.ConstraintContext()

    i0 = tirx.Var("i0", "int64")
    i1 = tirx.Var("i1", "int64")
    n, m = tvm_tirx.tirx.Var("n", "int64"), tvm_tirx.tirx.Var("m", "int64")
    outer = (n + 31) // 32
    PS = tvm_tirx.sym.ProofStrength

    non_negative = tvm_tirx.sym.ConstIntBound(0, tvm_tirx.sym.ConstIntBound.POS_INF)
    if non_negative.min_value != tvm_tirx.sym.ConstIntBound.NEG_INF:
        ana_context.append(tvm_tirx.sym.PredicateConstraint(n >= non_negative.min_value))
    if non_negative.max_value != tvm_tirx.sym.ConstIntBound.POS_INF:
        ana_context.append(tvm_tirx.sym.PredicateConstraint(n <= non_negative.max_value))
    ana.sync_constraint_context(ana_context)
    if non_negative.min_value != tvm_tirx.sym.ConstIntBound.NEG_INF:
        ana_context.append(tvm_tirx.sym.PredicateConstraint(m >= non_negative.min_value))
    if non_negative.max_value != tvm_tirx.sym.ConstIntBound.POS_INF:
        ana_context.append(tvm_tirx.sym.PredicateConstraint(m <= non_negative.max_value))
    ana.sync_constraint_context(ana_context)
    ana_context.append(tvm_tirx.sym.RangeConstraint(i0, tvm_tirx.ir.Range(0, outer)))
    ana.sync_constraint_context(ana_context)
    ana_context.append(tvm_tirx.sym.RangeConstraint(i1, tvm_tirx.ir.Range(0, 32)))
    ana.sync_constraint_context(ana_context)
    assert not ana.can_prove(i0 * 32 + i1 < (n + 31) // 32 * 32, PS.DEFAULT)
    assert ana.can_prove(i0 * 32 + i1 < (n + 31) // 32 * 32, PS.SYMBOLIC_BOUND)
    assert ana.can_prove(i0 * 32 + i1 < (n + 31) // 32 * 32 + m, PS.SYMBOLIC_BOUND)
    assert ana.can_prove(i0 * 32 + i1 + 1 <= (n + 31) // 32 * 32, PS.SYMBOLIC_BOUND)
    assert ana.can_prove((n + 31) // 32 * 32 >= i0 * 32 + i1 + 1, PS.SYMBOLIC_BOUND)
    assert ana.can_prove((n + 31) // 32 * 32 >= i0 * 32 + i1, PS.SYMBOLIC_BOUND)


def test_regression_simplify_inf_recursion():
    ana = tvm_tirx.sym.Analyzer()
    cond = tirx.Var("cond", "int32")

    res = (
        tvm_tirx.tirx.NE(cond, 0).astype("int8") - tvm_tirx.tirx.NE(cond, 0).astype("int8")
    ).astype("int32") == 0
    # regression in a previous case
    # try compare and int set recursive call can cause infinite loop
    ana.rewrite_simplify(res)


def test_context_replacement_and_conflicting_binding():
    ana = tvm_tirx.sym.Analyzer()
    ana_context = tvm_tirx.sym.ConstraintContext()
    x = tirx.Var("x", "int64")

    ana_context.append(tvm_tirx.sym.RangeConstraint(x, tvm_tirx.ir.Range(0, 10)))
    ana.sync_constraint_context(ana_context)
    ana_context = tvm_tirx.sym.ConstraintContext()
    ana_context.append(tvm_tirx.sym.RangeConstraint(x, tvm_tirx.ir.Range(0, 5)))
    ana.sync_constraint_context(ana_context)
    assert ana.can_prove(x < 5)

    with pytest.raises(
        ValueError,
        match="cannot redefine variable",
    ):
        ana_context.append(tvm_tirx.sym.RangeConstraint(x, tvm_tirx.ir.Range(0, 3)))
        ana.sync_constraint_context(ana_context)


def test_simplify_floor_mod_with_linear_offset():
    """
    Test that the floor_mod is simplified correctly when the offset is linear.
    """
    ana = tvm_tirx.sym.Analyzer()
    past_decoder_sequence_length = tirx.Var("past_decoder_sequence_length", "int64")
    expr1 = (past_decoder_sequence_length + 1) * 64
    divisor1 = (past_decoder_sequence_length + 1) * 32
    assert ana.can_prove_equal(tvm_tirx.tirx.floormod(expr1, divisor1), 0)
    divisor2 = 32 * (past_decoder_sequence_length + 1)
    assert ana.can_prove_equal(tvm_tirx.tirx.floormod(expr1, divisor2), 0)


def test_simplify_uint_floormod_const_scale_divisible():
    """uint32 floormod(x * c1, c2) -> 0 when c1 % c2 == 0 (overflow-free)."""
    ana = tvm_tirx.sym.Analyzer()
    q = tirx.Var("q_stage_idx", "uint32")
    expr = q * tirx.Cast("uint32", 128)
    mod = expr % tirx.const(4, "uint32")
    assert ana.can_prove_equal(mod, tirx.const(0, "uint32"))
    tvm_tirx.ir.assert_structural_equal(ana.rewrite_simplify(mod), tirx.const(0, "uint32"))


def test_simplify_float_division():
    # Test for the discussion:
    # https://discuss.tvm.apache.org/t/discuss-is-constant-division-to-multiplication-rewrite-in-tvm-necessary/18615
    ana = tvm_tirx.sym.Analyzer()
    x = tirx.Var("x", "float32")
    ry = x / 27
    # in old version, the division will be rewritten into x * T.float32(1 / 27)
    sy = ana.rewrite_simplify(ry)
    tvm_tirx.ir.assert_structural_equal(ry, sy)


@pytest.mark.parametrize("select", [tirx.Select, tirx.if_then_else])
def test_nested_conditions_stay_fast(select):
    """The work follows the size of the expression, which doubles with each level."""
    visited = []
    for levels in (3, 4, 5):
        value = tirx.Var("x0", "int32")
        for x in [tirx.Var(f"x{i}", "int32") for i in range(1, levels + 1)]:
            value = select(value < x, x, value)
        analyzer = tvm_tirx.sym.Analyzer()
        analyzer.simplify(value)
        visited.append(analyzer.rewrite_simplify_stats.nodes_visited)
    # Without reuse of the results, each level multiplies the work by more than 10.
    assert visited[1] < 5 * visited[0] and visited[2] < 5 * visited[1], visited


def test_reused_select_follows_nested_conditions():
    """A result found inside a branch is not reused where its condition does not hold."""
    a, b, x, y, z = (tirx.Var(name, "int32") for name in "abxyz")
    select = tirx.Select
    shared = select(x < 5, y, z)
    inner = select(b < 0, shared, shared * 2)
    expression = select(a < 0, select(x < 3, inner, inner), select(x >= 8, inner, inner))
    small = select(b < 0, y, y * 2)
    large = select(b < 0, z, z * 2)
    at_least_8 = tirx.LE(tvm_tirx.ir.IntImm("int32", 8), x)
    expected = select(a < 0, select(x < 3, small, inner), select(at_least_8, large, inner))
    tvm_tirx.ir.assert_structural_equal(tvm_tirx.sym.Analyzer().simplify(expression), expected)


if __name__ == "__main__":
    tvm_tirx.testing.main()
