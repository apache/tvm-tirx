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
"""Primitive-expression overloads for shared IR expressions."""

import dis
import sys
import threading

from tvm_tirx.ir.location import UNKNOWN_LOC, Location

from ..runtime import DataTypeCode
from ._constant import const
from .expr import Expr, FloatImm, IntImm, TensorRegion, is_prim_expr
from .prim import _ffi_api as _prim_ffi_api
from .type import PrimType


def div_ambiguity_error() -> RuntimeError:
    return RuntimeError(
        "TVM supports multiple types of integer divisions, "
        + "please call div, indexdiv/indexmod, floordiv/floormod "
        + " or truncdiv/truncmod directly to avoid ambiguity in the code."
    )


def _dtype_is_int(value):
    if isinstance(value, int):
        return True
    if isinstance(value, ExprOp):
        return value.expr_ty().matches_code(DataTypeCode.INT)
    if is_prim_expr(value):
        return value.ty.matches_code(DataTypeCode.INT)
    return False


def _dtype_is_float(value):
    if isinstance(value, float):
        return True
    if isinstance(value, ExprOp):
        return value.expr_ty().matches_code(DataTypeCode.FLOAT)
    if is_prim_expr(value):
        return value.ty.matches_code(DataTypeCode.FLOAT)
    return False


def _is_scalar_operand(value):
    if isinstance(value, TensorRegion):
        raise TypeError(
            "TensorRegion is not a primitive operand; construct a TensorLoad explicitly"
        )
    return isinstance(value, ExprOp | int | float) or is_prim_expr(value)


class ExprOp:
    """Operator overloading for Expr like expressions."""

    # TODO(tkonolige): use inspect to add source information to these objects

    def expr_ty(self) -> PrimType:
        """Return the compile-time primitive type for expression operators."""
        ty = getattr(self, "ty", None)
        if isinstance(ty, PrimType):
            return ty
        raise TypeError(f"Cannot determine PrimType for {type(self).__name__}")

    def __add__(self, other: Expr) -> Expr:
        if not _is_scalar_operand(other):
            return NotImplemented
        return _prim_ffi_api._OpAdd(self, other, UNKNOWN_LOC)  # type: ignore

    def __radd__(self, other: Expr) -> Expr:
        if not _is_scalar_operand(other):
            return NotImplemented
        return _prim_ffi_api._OpAdd(other, self, UNKNOWN_LOC)  # type: ignore

    def __sub__(self, other: Expr) -> Expr:
        if not _is_scalar_operand(other):
            return NotImplemented
        return _prim_ffi_api._OpSub(self, other, UNKNOWN_LOC)  # type: ignore

    def __rsub__(self, other: Expr) -> Expr:
        if not _is_scalar_operand(other):
            return NotImplemented
        return _prim_ffi_api._OpSub(other, self, UNKNOWN_LOC)  # type: ignore

    def __mul__(self, other: Expr) -> Expr:
        if not _is_scalar_operand(other):
            return NotImplemented
        return _prim_ffi_api._OpMul(self, other, UNKNOWN_LOC)  # type: ignore

    def __rmul__(self, other: Expr) -> Expr:
        if not _is_scalar_operand(other):
            return NotImplemented
        return _prim_ffi_api._OpMul(other, self, UNKNOWN_LOC)  # type: ignore

    def __div__(self, other: Expr) -> Expr:
        if not _is_scalar_operand(other):
            return NotImplemented
        if _dtype_is_int(self) and _dtype_is_int(other):
            raise div_ambiguity_error()
        return _prim_ffi_api._OpDiv(self, other, UNKNOWN_LOC)  # type: ignore

    def __rdiv__(self, other: Expr) -> Expr:
        if not _is_scalar_operand(other):
            return NotImplemented
        if _dtype_is_int(self) and _dtype_is_int(other):
            raise div_ambiguity_error()
        return _prim_ffi_api._OpDiv(other, self, UNKNOWN_LOC)  # type: ignore

    def __truediv__(self, other: Expr) -> Expr:
        if not _is_scalar_operand(other):
            return NotImplemented
        if _dtype_is_int(self) and _dtype_is_int(other):
            raise div_ambiguity_error()
        return _prim_ffi_api._OpDiv(self, other, UNKNOWN_LOC)  # type: ignore

    def __rtruediv__(self, other: Expr) -> Expr:
        if not _is_scalar_operand(other):
            return NotImplemented
        if _dtype_is_int(self) and _dtype_is_int(other):
            raise div_ambiguity_error()
        return _prim_ffi_api._OpDiv(other, self, UNKNOWN_LOC)  # type: ignore

    def __floordiv__(self, other: Expr) -> Expr:
        return _prim_ffi_api._OpFloorDiv(self, other, UNKNOWN_LOC)  # type: ignore

    def __rfloordiv__(self, other: Expr) -> Expr:
        return _prim_ffi_api._OpFloorDiv(other, self, UNKNOWN_LOC)  # type: ignore

    def __mod__(self, other: Expr) -> Expr:
        return _prim_ffi_api._OpFloorMod(self, other, UNKNOWN_LOC)  # type: ignore

    def __rmod__(self, other: Expr) -> Expr:
        return _prim_ffi_api._OpFloorMod(other, self, UNKNOWN_LOC)  # type: ignore

    def __neg__(self) -> Expr:
        neg_one = const(-1, self.expr_ty().dtype)
        return self.__mul__(neg_one)

    def __lshift__(self, other: Expr) -> Expr:
        return _prim_ffi_api.left_shift(self, other, UNKNOWN_LOC)  # type: ignore

    def __rlshift__(self, other: Expr) -> Expr:
        return _prim_ffi_api.left_shift(other, self, UNKNOWN_LOC)  # type: ignore

    def __rshift__(self, other: Expr) -> Expr:
        return _prim_ffi_api.right_shift(self, other, UNKNOWN_LOC)  # type: ignore

    def __rrshift__(self, other: Expr) -> Expr:
        return _prim_ffi_api.right_shift(other, self, UNKNOWN_LOC)  # type: ignore

    def __and__(self, other: Expr) -> Expr:
        return _prim_ffi_api.bitwise_and(self, other, UNKNOWN_LOC)  # type: ignore

    def __rand__(self, other: Expr) -> Expr:
        return _prim_ffi_api.bitwise_and(other, self, UNKNOWN_LOC)  # type: ignore

    def __or__(self, other: Expr) -> Expr:
        return _prim_ffi_api.bitwise_or(self, other, UNKNOWN_LOC)  # type: ignore

    def __ror__(self, other: Expr) -> Expr:
        return _prim_ffi_api.bitwise_or(other, self, UNKNOWN_LOC)  # type: ignore

    def __xor__(self, other: Expr) -> Expr:
        return _prim_ffi_api.bitwise_xor(self, other, UNKNOWN_LOC)  # type: ignore

    def __rxor__(self, other: Expr) -> Expr:
        return _prim_ffi_api.bitwise_xor(other, self, UNKNOWN_LOC)  # type: ignore

    def __invert__(self) -> Expr:
        if _dtype_is_float(self):
            raise RuntimeError("Cannot use ~ operator on float type Expr.")
        return _prim_ffi_api.BitwiseNot(self, UNKNOWN_LOC)  # type: ignore

    def __lt__(self, other: Expr) -> Expr:
        return _prim_ffi_api._OpLT(self, other, UNKNOWN_LOC)  # type: ignore

    def __le__(self, other: Expr) -> Expr:
        return _prim_ffi_api._OpLE(self, other, UNKNOWN_LOC)  # type: ignore

    def __eq__(self, other: Expr) -> Expr:
        return EqualOp(self, other)

    def __ne__(self, other: Expr) -> Expr:
        return NotEqualOp(self, other)

    def __gt__(self, other: Expr) -> Expr:
        return _prim_ffi_api._OpGT(self, other, UNKNOWN_LOC)  # type: ignore

    def __ge__(self, other: Expr) -> Expr:
        return _prim_ffi_api._OpGE(self, other, UNKNOWN_LOC)  # type: ignore

    def __nonzero__(self):
        raise ValueError(
            "Cannot use and / or / not operator to Expr, hint: use tvm_tirx.ir.prim.all / "
            "tvm_tirx.ir.prim.any, if it is None checking, use node is not None"
        )

    def __bool__(self) -> bool:
        return self.__nonzero__()

    def equal(self, other: Expr, loc: Location = UNKNOWN_LOC) -> bool:
        """Build an equal check expression with other expr.

        Parameters
        ----------
        other : Expr
            The other expression

        loc : Location, optional
            The location of the cast in the source.

        Returns
        -------
        ret : Expr
            The equality expression.
        """
        return _prim_ffi_api._OpEQ(self, other, loc)  # type: ignore

    def astype(self, dtype: str | PrimType, loc: Location = UNKNOWN_LOC) -> Expr:
        """Cast the expression to other type.

        Parameters
        ----------
        dtype : str
            The type of new expression

        loc : Location, optional
            The location of the cast in the source.

        Returns
        -------
        expr : Expr
            Expression with new type
        """
        return _prim_ffi_api._cast(self, dtype, loc)  # type: ignore


# Source predicates of the active `IRBuilder.line_trace_scope`s on this thread,
# innermost last. Each tells whether a Python file is the user program being
# traced (as opposed to TIRx or another excluded implementation directory).
_TRACED_USER_SOURCE = threading.local()


def _traced_user_frame():
    """The frame that called ``bool()``, if it is user code under a line trace, else None."""
    checks = getattr(_TRACED_USER_SOURCE, "stack", None)
    if not checks:
        return None
    frame = sys._getframe(1)  # pylint: disable=protected-access
    while frame is not None and frame.f_code.co_filename == __file__:
        frame = frame.f_back
    if frame is not None and checks[-1](frame.f_code.co_filename):
        return frame
    return None


def _is_truth_test(frame) -> bool:
    """Whether the statement that ``frame`` runs asks for the truth of a comparison itself.

    ``if``, ``while``, ``assert``, ``and``, ``or``, ``not`` and a chain ``a == b == c`` test
    the value with a jump, ``UNARY_NOT`` or ``TO_BOOL``. Python 3.13 and later can do this
    in ``COMPARE_OP``, which also compares the items of two sequences. A lookup such as
    ``x in xs``, ``table[x]`` or ``xs.index(x)`` calls ``bool()`` from another instruction.
    """
    code, index = frame.f_code.co_code, frame.f_lasti
    while dis.opname[code[index]] == "EXTENDED_ARG":
        index += 2
    return dis.opname[code[index]].startswith(
        ("POP_JUMP", "JUMP_IF", "UNARY_NOT", "TO_BOOL", "COMPARE_OP")
    )


def _is_scalar_expr(value) -> bool:
    return isinstance(value, EqualOp | NotEqualOp) or is_prim_expr(value)


def _deferred_equal_as_bool(a, b, loc: Location, op: str = "==") -> bool:
    """Decide ``bool(a == b)`` for a deferred ``==`` / ``!=``.

    Python equality between IR objects is identity, which keeps ``var in [...]``,
    dict lookups and "is it provably 1?" shortcuts in compiler code working. A
    traced program, however, runs its Python ``if`` once while it is built, so
    there ``if x == 0:`` on a symbolic ``x`` would silently take one branch for
    every thread. In the same way, the chain ``a == b == c`` keeps only one of its
    two comparisons. In traced user code, a comparison against a literal, or one
    whose truth a statement tests, must therefore fold to a constant, and raises
    otherwise. Lookups among symbolic expressions keep using identity.
    """
    frame = _traced_user_frame()
    if frame is None:
        return a.same_as(b)
    literal = int | float | IntImm | FloatImm
    if isinstance(a, literal) or isinstance(b, literal):
        needs_value = True
    else:
        needs_value = (
            _is_scalar_expr(a)
            and _is_scalar_expr(b)
            and a.same_as(b) is not True
            and _is_truth_test(frame)
        )
    if needs_value:
        folded = _prim_ffi_api._OpEQ(a, b, loc)  # type: ignore
        if isinstance(folded, IntImm):
            return bool(folded.value)
        raise ValueError(
            f"Cannot convert `{a} {op} {b}` to a Python bool: its value is only known at "
            "runtime, but Python needs it once, while the program is traced. To branch at "
            "runtime, use `T.if_(...)` (or a select / predicate). To combine comparisons, put "
            "each in parentheses, `(a == 0) & (b == 0)`: `&` and `|` bind tighter than `==`, "
            "so Python reads `a == 0 & b == 0` as the chain `a == (0 & b) == 0`. To ask for "
            "the same expression object, use `a.same_as(b)`."
        )
    return a.same_as(b)


class EqualOp(ExprOp):
    """Deferred equal operator.

    This is used to support sugar that a == b can either
    mean Object.same_as or Object.equal.

    Parameters
    ----------
    a : Expr
        Left operand.

    b : Expr
        Right operand.

    loc : Location, optional
        The location of the cast in the source.
    """

    # This class is not manipulated by C++. So use python's identity check function is sufficient
    same_as = object.__eq__

    def __init__(self, a: Expr, b: Expr, loc: Location = UNKNOWN_LOC):
        if not isinstance(loc, Location):
            raise TypeError("loc must be a Location")
        self.a = a
        self.b = b
        self.loc = loc

    def __nonzero__(self) -> bool:
        return _deferred_equal_as_bool(self.a, self.b, self.loc)

    def __bool__(self) -> bool:
        return self.__nonzero__()

    def __tvm_ffi_object__(self) -> Expr:
        """Convert object."""
        return _prim_ffi_api._OpEQ(self.a, self.b, self.loc)  # type: ignore

    def expr_ty(self) -> PrimType:
        """Compile-time type of the equality result."""
        return PrimType("bool")

    def __repr__(self) -> str:
        return f"EqualOp({self.a!r}, {self.b!r})"


class NotEqualOp(ExprOp):
    """Deferred NE operator.

    This is used to support sugar that a != b can either
    mean not Object.same_as or make.NE.

    Parameters
    ----------
    a : Expr
        Left operand.

    b : Expr
        Right operand.

    loc : Location, optional
        The location of the cast in the source.
    """

    # This class is not manipulated by C++. So use python's identity check function is sufficient
    same_as = object.__eq__

    def __init__(self, a: Expr, b: Expr, loc: Location = UNKNOWN_LOC) -> None:
        if not isinstance(loc, Location):
            raise TypeError("loc must be a Location")
        self.a = a
        self.b = b
        self.loc = loc

    def __nonzero__(self) -> bool:
        return not _deferred_equal_as_bool(self.a, self.b, self.loc, "!=")

    def __bool__(self) -> bool:
        return self.__nonzero__()

    def __tvm_ffi_object__(self) -> Expr:
        """Convert object."""
        return _prim_ffi_api._OpNE(self.a, self.b, self.loc)  # type: ignore

    def expr_ty(self) -> PrimType:
        """Compile-time type of the inequality result."""
        return PrimType("bool")

    def __repr__(self) -> str:
        return f"NotEqualOp({self.a!r}, {self.b!r})"


__add__ = ExprOp.__add__
__radd__ = ExprOp.__radd__
__sub__ = ExprOp.__sub__
__rsub__ = ExprOp.__rsub__
__mul__ = ExprOp.__mul__
__rmul__ = ExprOp.__rmul__
__div__ = ExprOp.__div__
__rdiv__ = ExprOp.__rdiv__
__truediv__ = ExprOp.__truediv__
__rtruediv__ = ExprOp.__rtruediv__
__floordiv__ = ExprOp.__floordiv__
__rfloordiv__ = ExprOp.__rfloordiv__
__mod__ = ExprOp.__mod__
__rmod__ = ExprOp.__rmod__
__neg__ = ExprOp.__neg__
__lshift__ = ExprOp.__lshift__
__rlshift__ = ExprOp.__rlshift__
__rshift__ = ExprOp.__rshift__
__rrshift__ = ExprOp.__rrshift__
__and__ = ExprOp.__and__
__rand__ = ExprOp.__rand__
__or__ = ExprOp.__or__
__ror__ = ExprOp.__ror__
__xor__ = ExprOp.__xor__
__rxor__ = ExprOp.__rxor__
__invert__ = ExprOp.__invert__
__lt__ = ExprOp.__lt__
__le__ = ExprOp.__le__
__eq__ = ExprOp.__eq__
__ne__ = ExprOp.__ne__
__gt__ = ExprOp.__gt__
__ge__ = ExprOp.__ge__
equal = ExprOp.equal
astype = ExprOp.astype
