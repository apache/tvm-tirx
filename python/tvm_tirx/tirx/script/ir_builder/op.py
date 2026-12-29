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
"""TIRx expression operators and intrinsic namespaces."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

from tvm_tirx import ir
from tvm_tirx import ir as _ir
from tvm_tirx import tirx as _tir
from tvm_tirx import tirx as tir

# pylint: disable=unused-import
from tvm_tirx.codegen.llvm import lookup_intrinsic_id as llvm_lookup_intrinsic_id
from tvm_tirx.ir import Call, CallEffectKind, Var
from tvm_tirx.ir._expose_api import (
    _expose_op,
    _expose_type,
    _init_exposed_op_api,
    _make_op_api,
    _publish_op,
    _publish_type,
    _set_api_and_export,
)
from tvm_tirx.ir.location import UNKNOWN_LOC, Location
from tvm_tirx.ir.prim import _ffi_api as _prim_ffi
from tvm_tirx.ir.prim import _ffi_api as _prim_ffi_api
from tvm_tirx.ir.prim.vector_expr import Broadcast, Ramp, Shuffle
from tvm_tirx.script.ir_builder import base as _base
from tvm_tirx.script.ir_builder.base import IRBuilder
from tvm_tirx.script.ir_builder.base import auto_emit_void_call as _auto_emit_void_call
from tvm_tirx.script.ir_builder.frame import IRModuleFrame
from tvm_tirx.script.ir_builder.stmt import _as_expr as _as_expr
from tvm_tirx.tirx import Expr, is_tensor_var
from tvm_tirx.tirx import op as _tir_op

# import tirx.expr for direct ir construction to pass structural_equal comparison
from tvm_tirx.tirx.expr import (
    EQ,
    GE,
    GT,
    LE,
    LT,
    NE,
    Add,
    And,
    BitwiseAnd,
    BitwiseNot,
    BitwiseOr,
    BitwiseXor,
    Cast,
    Div,
    FloorDiv,
    FloorMod,
    LShift,
    Max,
    Min,
    Mod,
    Mul,
    Not,
    Or,
    RShift,
    Select,
    Sub,
)
from tvm_tirx.tirx.op import CallFFIKernelAttr

from .external_kernel import call_kernel as _call_kernel

call_kernel = _auto_emit_void_call(_call_kernel)

# pylint: enable=unused-import


@_auto_emit_void_call
def _call_global(func: ir.GlobalVar, *args: Expr) -> Call:
    """Build a TIRX call using the declared function's exact result type."""
    if IRBuilder.is_in_scope():
        for module_frame in reversed(list(IRBuilder.current().frames)):
            if isinstance(module_frame, IRModuleFrame) and func in module_frame.functions:
                declaration = module_frame.functions[func]
                if isinstance(declaration, tir.Function):
                    # The Relax-facing signature may erase pointer results to Any.
                    return Call(
                        func,
                        args,
                        ty=declaration.ret_type,
                    )
                break
    if isinstance(func.ty, ir.FuncType):
        return Call(
            func,
            args,
            ty=func.ty.ret_type,
        )
    return Call(func, args)


def cast(value, dtype=None, *, ty=None, loc: Location = UNKNOWN_LOC):
    """Cast an expression to the requested data type.

    The result type may be passed positionally as ``cast(value, dtype)``,
    as ``cast(value, dtype=dtype)`` or as ``cast(value, ty=ty)``. Supply
    exactly one non-None type. The source location is keyword-only.
    """
    if dtype is not None:
        if ty is not None:
            raise TypeError("cast accepts only one of dtype and ty")
        ty = dtype
    if ty is None:
        raise TypeError("cast requires a dtype or ty argument")
    return _prim_ffi_api._cast(value, ty, loc)  # type: ignore[attr-defined]


_reinterpret_raw = _make_op_api(_ir.Op.get("tirx.reinterpret"), __name__)


def reinterpret(value, ty, *, loc: Location = UNKNOWN_LOC):
    """Reinterpret the bits of an expression as the requested type.

    The result type may be passed positionally, as in ``cast(value, dtype)``,
    or as ``reinterpret(value, ty=ty)``. The source location is keyword-only.
    """
    return _reinterpret_raw(value, ty=ty, loc=loc)


def Let(  # pylint: disable=invalid-name
    expr: Expr,
    where: dict[Var, Expr],  # pylint: disable=redefined-outer-name
) -> Expr:
    """Create a Let expression binding"""
    assert len(where) == 1, "T.Let only allows `where` to have exactly one element"
    var, value = next(iter(where.items()))  # pylint: disable=redefined-outer-name
    return tir.Let(var, value, expr)


def min(a: Expr, b: Expr, loc: Location = UNKNOWN_LOC) -> Expr:  # pylint: disable=redefined-builtin
    """Compute the minimum value of two expressions.

    Parameters
    ----------
    a : Expr
        The left hand operand

    b : Expr
        The right hand operand

    loc : Location, optional
        The location of the expression in the source code.

    Returns
    -------
    res : Expr
        The result expression.
    """
    return _prim_ffi_api._OpMin(a, b, loc)  # type: ignore[attr-defined]


def max(a: Expr, b: Expr, loc: Location = UNKNOWN_LOC) -> Expr:  # pylint: disable=redefined-builtin
    """Compute the maximum value of two expressions.

    Parameters
    ----------
    a : Expr
        The left hand operand

    b : Expr
        The right hand operand

    loc : Location, optional
        The location of the expression in the source code.

    Returns
    -------
    res : Expr
        The result expression.
    """
    return _prim_ffi_api._OpMax(a, b, loc)  # type: ignore[attr-defined]


class WebGPUNamespace:
    """The WebGPU intrinsics submodule."""

    @staticmethod
    @_auto_emit_void_call
    def subgroup_shuffle(var, lane, *, ty=None, loc: Location = UNKNOWN_LOC):
        if is_tensor_var(var):
            var = var[0]
        return Call(
            "tirx.webgpu.subgroup_shuffle",
            [var, lane],
            loc=loc,
            ty=ty,
        )

    @staticmethod
    @_auto_emit_void_call
    def subgroup_shuffle_up(var, delta, *, ty=None, loc: Location = UNKNOWN_LOC):
        if is_tensor_var(var):
            var = var[0]
        return Call(
            "tirx.webgpu.subgroup_shuffle_up",
            [var, delta],
            loc=loc,
            ty=ty,
        )

    @staticmethod
    @_auto_emit_void_call
    def subgroup_shuffle_down(var, delta, *, ty=None, loc: Location = UNKNOWN_LOC):
        if is_tensor_var(var):
            var = var[0]
        return Call(
            "tirx.webgpu.subgroup_shuffle_down",
            [var, delta],
            loc=loc,
            ty=ty,
        )


webgpu = WebGPUNamespace()


def register_script_namespace(name: str, namespace: object) -> object:
    """Bind an explicit construction namespace to T and its builder aliases.

    Parameters
    ----------
    name : str
        Attribute name under which the namespace is published.
    namespace : object
        Module or custom namespace instance to bind without copying its members.

    Returns
    -------
    namespace : object
        The supplied object, also available as T.<name>.

    Notes
    -----
    This updates explicit script attributes, not standalone parser defaults.
    Use parser.register_namespace separately when text should resolve a root name.
    """
    globals()[name] = namespace
    if name not in __all__:
        __all__.append(name)
    for module_name in (
        "tvm_tirx.tirx.script.ir_builder",
        "tvm_tirx.tirx.script",
    ):
        module = sys.modules.get(module_name)
        if module is not None:
            _set_api_and_export(module, name, namespace)
    return namespace


def expose_script_op(name: str) -> Callable[..., Any] | None:
    """Select a completed Op and publish it to declared API destinations.

    Parameters
    ----------
    name : str
        Fully qualified native op name whose definition is ready for publication.

    Returns
    -------
    binding : Callable[..., Any] or None
        The built-in script binding for an ir, prim or tirx prefix. Other roots
        return None; callers read their extension's explicitly declared API module.

    Raises
    ------
    ValueError
        If a matching destination has a non-callable binding at the op name.

    Notes
    -----
    All matching destinations receive the selection before the result is returned.
    An extension declares its destinations with _init_exposed_op_api; exposure
    does not register a parser default or infer an extension's script destination.
    """
    _expose_op(name)
    prefix = name.partition(".")[0]
    if prefix in ("ir", "prim", "tirx"):
        return _publish_op(
            name,
            prefix,
            sys.modules["tvm_tirx.tirx.script.ir_builder"],
            _auto_emit_void_call,
        )
    return None


def expose_script_type(type_key: str) -> Callable[..., Any] | None:
    """Select a completed Type and publish it to declared API destinations.

    Parameters
    ----------
    type_key : str
        Fully qualified native type key whose reflection and constructor are ready.

    Returns
    -------
    binding : Callable[..., Any] or None
        The built-in script binding for an ir or tirx prefix. Other roots return
        None; callers read their extension's explicitly declared API module.

    Raises
    ------
    ValueError
        If a matching destination has a non-callable binding at a type alias.

    Notes
    -----
    All matching destinations receive the selection before the result is returned.
    An extension declares its destinations with _init_exposed_type_api; exposure
    does not register a parser default or infer an extension's script destination.
    """
    _expose_type(type_key)
    prefix = type_key.partition(".")[0]
    if prefix in ("ir", "tirx"):
        return _publish_type(type_key, prefix, sys.modules["tvm_tirx.tirx.script.ir_builder"])
    return None


abs = _auto_emit_void_call(_tir_op.abs)  # pylint: disable=redefined-builtin


acos = _auto_emit_void_call(_tir_op.acos)


acosh = _auto_emit_void_call(_tir_op.acosh)


address_of = _auto_emit_void_call(_tir_op.address_of)


asin = _auto_emit_void_call(_tir_op.asin)


asinh = _auto_emit_void_call(_tir_op.asinh)


atan = _auto_emit_void_call(_tir_op.atan)


atan2 = _auto_emit_void_call(_tir_op.atan2)


atanh = _auto_emit_void_call(_tir_op.atanh)


bitwise_and = _auto_emit_void_call(_tir_op.bitwise_and)


bitwise_not = _auto_emit_void_call(_tir_op.bitwise_not)


bitwise_or = _auto_emit_void_call(_tir_op.bitwise_or)


bitwise_xor = _auto_emit_void_call(_tir_op.bitwise_xor)


copysign = _auto_emit_void_call(_tir_op.copysign)


cos = _auto_emit_void_call(_tir_op.cos)


cosh = _auto_emit_void_call(_tir_op.cosh)


erf = _auto_emit_void_call(_tir_op.erf)


exp = _auto_emit_void_call(_tir_op.exp)


exp2 = _auto_emit_void_call(_tir_op.exp2)


exp10 = _auto_emit_void_call(_tir_op.exp10)


gpu_thread_filter = _auto_emit_void_call(_tir_op.gpu_thread_filter)


gpu_active_thread_selector = _auto_emit_void_call(_tir_op.gpu_active_thread_selector)


ceildiv = _auto_emit_void_call(_tir_op.ceildiv)


floordiv = _auto_emit_void_call(_tir_op.floordiv)


floormod = _auto_emit_void_call(_tir_op.floormod)


fmod = _auto_emit_void_call(_tir_op.fmod)


fma = _auto_emit_void_call(_tir_op.fma)


hypot = _auto_emit_void_call(_tir_op.hypot)


infinity = _auto_emit_void_call(_tir_op.infinity)


isfinite = _auto_emit_void_call(_tir_op.isfinite)


isinf = _auto_emit_void_call(_tir_op.isinf)


isnan = _auto_emit_void_call(_tir_op.isnan)


isnullptr = _auto_emit_void_call(_tir_op.isnullptr)


ldexp = _auto_emit_void_call(_tir_op.ldexp)


log = _auto_emit_void_call(_tir_op.log)


log1p = _auto_emit_void_call(_tir_op.log1p)


log2 = _auto_emit_void_call(_tir_op.log2)


log10 = _auto_emit_void_call(_tir_op.log10)


max_value = _auto_emit_void_call(_tir_op.max_value)


min_value = _auto_emit_void_call(_tir_op.min_value)


nextafter = _auto_emit_void_call(_tir_op.nextafter)


popcount = _auto_emit_void_call(_tir_op.popcount)


rsqrt = _auto_emit_void_call(_tir_op.rsqrt)


shift_left = _auto_emit_void_call(_tir_op.shift_left)


shift_right = _auto_emit_void_call(_tir_op.shift_right)


sigmoid = _auto_emit_void_call(_tir_op.sigmoid)


sin = _auto_emit_void_call(_tir_op.sin)


sinh = _auto_emit_void_call(_tir_op.sinh)


sqrt = _auto_emit_void_call(_tir_op.sqrt)


tan = _auto_emit_void_call(_tir_op.tan)


tanh = _auto_emit_void_call(_tir_op.tanh)


gpu_thread_return = _auto_emit_void_call(_tir_op.gpu_thread_return)


truncdiv = _auto_emit_void_call(_tir_op.truncdiv)


truncmod = _auto_emit_void_call(_tir_op.truncmod)


ptr_byte_offset = _auto_emit_void_call(_tir_op.ptr_byte_offset)


throw_last_error = _auto_emit_void_call(_tir_op.throw_last_error)


stack_alloca = _auto_emit_void_call(_tir_op.stack_alloca)


stack_make_shape = _auto_emit_void_call(_tir_op.stack_make_shape)


stack_make_dltensor = _auto_emit_void_call(_tir_op.stack_make_dltensor)


store_return = _tir_op.store_return


call_packed = _auto_emit_void_call(_tir_op.call_packed)


_call_ffi_kernel_raw = _make_op_api(_ir.Op.get("tirx.call_ffi_kernel"), __name__)


@_auto_emit_void_call
def call_ffi_kernel(*args, launch=None, **kwargs):
    """Call a kernel with a CUDA LaunchConfig, or read a printed low-level call."""
    if launch is not None:
        return _tir_op.call_ffi_kernel(*args, launch=launch, **kwargs)
    return _call_ffi_kernel_raw(*args, **kwargs)


call_cpacked = _auto_emit_void_call(_tir_op.call_cpacked)


call_packed_lowered = _auto_emit_void_call(_tir_op.call_packed_lowered)


call_cpacked_lowered = _auto_emit_void_call(_tir_op.call_cpacked_lowered)


tensor_data_ptr = _auto_emit_void_call(_tir_op.tensor_data_ptr)


handle_add_byte_offset = _auto_emit_void_call(_tir_op.handle_add_byte_offset)


abi_field_set = _auto_emit_void_call(_tir_op.abi_field_set)


gpu_thread_invariant = _auto_emit_void_call(_tir_op.gpu_thread_invariant)


gpu_thread_allreduce = _auto_emit_void_call(_tir_op.gpu_thread_allreduce)


gpu_load_matrix_sync = _auto_emit_void_call(_tir_op.gpu_load_matrix_sync)


gpu_mma_sync = _auto_emit_void_call(_tir_op.gpu_mma_sync)


gpu_fill_fragment = _auto_emit_void_call(_tir_op.gpu_fill_fragment)


gpu_store_matrix_sync = _auto_emit_void_call(_tir_op.gpu_store_matrix_sync)


gpu_storage_sync = _auto_emit_void_call(_tir_op.gpu_storage_sync)
cpu_parallel_barrier = _auto_emit_void_call(_tir_op.cpu_parallel_barrier)


kernel_replace_point = _auto_emit_void_call(_tir_op.kernel_replace_point)


gpu_warp_shuffle = _auto_emit_void_call(_tir_op.gpu_warp_shuffle)


gpu_warp_shuffle_up = _auto_emit_void_call(_tir_op.gpu_warp_shuffle_up)


gpu_warp_shuffle_down = _auto_emit_void_call(_tir_op.gpu_warp_shuffle_down)


gpu_warp_shuffle_xor = _auto_emit_void_call(_tir_op.gpu_warp_shuffle_xor)


gpu_warp_activemask = _auto_emit_void_call(_tir_op.gpu_warp_activemask)


assume = _auto_emit_void_call(_tir_op.assume)
assume_aligned = _auto_emit_void_call(_tir_op.assume_aligned)
assume_always = _auto_emit_void_call(_tir_op.assume_always)


undef = _auto_emit_void_call(_tir_op.undef)


alloc_workspace = _auto_emit_void_call(_tir_op.alloc_workspace)


free_workspace = _auto_emit_void_call(_tir_op.free_workspace)


vscale = _auto_emit_void_call(_tir_op.vscale)


ignore_loop_partition = _auto_emit_void_call(_tir_op.ignore_loop_partition)


@_auto_emit_void_call
def call_intrin(func_name, *args, ty, attrs=None, loc: Location = UNKNOWN_LOC):
    """Call an intrinsic with an explicit result type."""
    return _tir_op.call_intrin(func_name, *args, attrs=attrs, loc=loc, ty=ty)


call_llvm_intrin = _auto_emit_void_call(_tir_op.call_llvm_intrin)


call_llvm_pure_intrin = _auto_emit_void_call(_tir_op.call_llvm_pure_intrin)


masked_load = _auto_emit_void_call(_tir_op.masked_load)


masked_store = _auto_emit_void_call(_tir_op.masked_store)


gpu_dp4a = _auto_emit_void_call(_tir_op.gpu_dp4a)


broadcast = Broadcast


ramp = Ramp


def logical_and(*values):
    """Construct scalar or vector conjunction from eager operands.

    Parameters
    ----------
    values : Expr or Python value
        One or more operands. Values implementing ``__tvm_ffi_object__`` are normalized first.
        Host pairs follow Python logical operations; IR pairs use scalar logical
        or vector bitwise operations according to their types.

    Returns
    -------
    result : Expr or Python value
        The conjunction reduced from left to right.

    Notes
    -----
    All arguments are evaluated before this call; it does not provide Python
    short-circuit evaluation of the argument expressions.
    """
    if not values:
        raise TypeError("logical_and requires at least one operand")
    values = [
        value.__tvm_ffi_object__() if hasattr(value, "__tvm_ffi_object__") else value
        for value in values
    ]
    result = values[0]
    for value in values[1:]:
        if not isinstance(result, _ir.Expr) and not isinstance(value, _ir.Expr):
            result = result and value
        else:
            lhs, rhs = _as_expr(result), _as_expr(value)
            result = _tir.And(lhs, rhs) if lhs.ty.is_scalar() and rhs.ty.is_scalar() else lhs & rhs
    return result


def logical_or(*values):
    """Construct scalar or vector disjunction from eager operands.

    Parameters
    ----------
    values : Expr or Python value
        One or more operands. Values implementing ``__tvm_ffi_object__`` are normalized first.
        Host pairs follow Python logical operations; IR pairs use scalar logical
        or vector bitwise operations according to their types.

    Returns
    -------
    result : Expr or Python value
        The disjunction reduced from left to right.

    Notes
    -----
    All arguments are evaluated before this call; it does not provide Python
    short-circuit evaluation of the argument expressions.
    """
    if not values:
        raise TypeError("logical_or requires at least one operand")
    values = [
        value.__tvm_ffi_object__() if hasattr(value, "__tvm_ffi_object__") else value
        for value in values
    ]
    result = values[0]
    for value in values[1:]:
        if not isinstance(result, _ir.Expr) and not isinstance(value, _ir.Expr):
            result = result or value
        else:
            lhs, rhs = _as_expr(result), _as_expr(value)
            result = _tir.Or(lhs, rhs) if lhs.ty.is_scalar() and rhs.ty.is_scalar() else lhs | rhs
    return result


def logical_not(value):
    """Negate a host or IR value.

    Parameters
    ----------
    value : Expr or Python value
        Operand to negate. Values implementing ``__tvm_ffi_object__`` are normalized first;
        IR expressions use primitive Not and host values use Python not.

    Returns
    -------
    result : Expr or bool
        The logical negation without testing an IR expression as a Python bool.
    """
    if hasattr(value, "__tvm_ffi_object__"):
        value = value.__tvm_ffi_object__()
    return _tir.Not(value) if isinstance(value, _ir.Expr) else not value


def select(condition, true_value, false_value):
    """Construct a scalar conditional or select a host value.

    Parameters
    ----------
    condition : Expr or Python value
        Scalar IR condition or host truth value. Conditions implementing ``__tvm_ffi_object__``
        are normalized before selection.
    true_value : Expr or Python value
        Value selected when the condition is true.
    false_value : Expr or Python value
        Value selected when the condition is false.

    Returns
    -------
    result : Expr or Python value
        A primitive if_then_else expression, or the selected host object.

    Notes
    -----
    Both Python value arguments are constructed before this call. The generated
    IR conditional evaluates only its selected arm at runtime.
    """
    if hasattr(condition, "__tvm_ffi_object__"):
        condition = condition.__tvm_ffi_object__()
    if not isinstance(condition, _ir.Expr):
        return true_value if condition else false_value
    return _tir.if_then_else(condition, true_value, false_value)


__all__ = [
    "EQ",
    "GE",
    "GT",
    "LE",
    "LT",
    "NE",
    "Add",
    "And",
    "BitwiseAnd",
    "BitwiseNot",
    "BitwiseOr",
    "BitwiseXor",
    "Broadcast",
    "Call",
    "CallEffectKind",
    "CallFFIKernelAttr",
    "Cast",
    "Div",
    "FloorDiv",
    "FloorMod",
    "LShift",
    "Let",
    "Max",
    "Min",
    "Mod",
    "Mul",
    "Not",
    "Or",
    "RShift",
    "Ramp",
    "Select",
    "Shuffle",
    "Sub",
    "abi_field_set",
    "abs",
    "acos",
    "acosh",
    "address_of",
    "alloc_workspace",
    "asin",
    "asinh",
    "assume",
    "assume_aligned",
    "assume_always",
    "atan",
    "atan2",
    "atanh",
    "bitwise_and",
    "bitwise_not",
    "bitwise_or",
    "bitwise_xor",
    "broadcast",
    "call_cpacked",
    "call_cpacked_lowered",
    "call_ffi_kernel",
    "call_intrin",
    "call_kernel",
    "call_llvm_intrin",
    "call_llvm_pure_intrin",
    "call_packed",
    "call_packed_lowered",
    "cast",
    "ceildiv",
    "copysign",
    "cos",
    "cosh",
    "cpu_parallel_barrier",
    "erf",
    "exp",
    "exp2",
    "exp10",
    "expose_script_op",
    "expose_script_type",
    "floordiv",
    "floormod",
    "fma",
    "fmod",
    "free_workspace",
    "gpu_active_thread_selector",
    "gpu_dp4a",
    "gpu_fill_fragment",
    "gpu_load_matrix_sync",
    "gpu_mma_sync",
    "gpu_storage_sync",
    "gpu_store_matrix_sync",
    "gpu_thread_allreduce",
    "gpu_thread_filter",
    "gpu_thread_invariant",
    "gpu_thread_return",
    "gpu_warp_activemask",
    "gpu_warp_shuffle",
    "gpu_warp_shuffle_down",
    "gpu_warp_shuffle_up",
    "gpu_warp_shuffle_xor",
    "handle_add_byte_offset",
    "hypot",
    "ignore_loop_partition",
    "infinity",
    "isfinite",
    "isinf",
    "isnan",
    "isnullptr",
    "kernel_replace_point",
    "ldexp",
    "llvm_lookup_intrinsic_id",
    "log",
    "log1p",
    "log2",
    "log10",
    "logical_and",
    "logical_not",
    "logical_or",
    "masked_load",
    "masked_store",
    "max",
    "max_value",
    "min",
    "min_value",
    "nextafter",
    "popcount",
    "ptr_byte_offset",
    "ramp",
    "register_script_namespace",
    "reinterpret",
    "rsqrt",
    "select",
    "shift_left",
    "shift_right",
    "sigmoid",
    "sin",
    "sinh",
    "sqrt",
    "stack_alloca",
    "stack_make_dltensor",
    "stack_make_shape",
    "store_return",
    "tan",
    "tanh",
    "tensor_data_ptr",
    "throw_last_error",
    "truncdiv",
    "truncmod",
    "undef",
    "vscale",
    "webgpu",
]

_Loc = _base.LocationEntry | _ir.Location | None


def if_then_else_(condition: Any, true_value: Any, false_value: Any) -> Any:
    """Implements :func:`tvm_tirx.script.ir_builder.parser_protocol.if_then_else_`."""
    return select(condition, true_value, false_value)


def and_(*values: Any) -> Any:
    """Implements :func:`tvm_tirx.script.ir_builder.parser_protocol.and_`."""
    return logical_and(*values)


def or_(*values: Any) -> Any:
    """Implements :func:`tvm_tirx.script.ir_builder.parser_protocol.or_`."""
    return logical_or(*values)


def not_(value: Any) -> Any:
    """Implements :func:`tvm_tirx.script.ir_builder.parser_protocol.not_`."""
    return logical_not(value)


def lt_(lhs: Any, rhs: Any, *, loc: _Loc = None) -> _ir.Expr:
    """Implements :func:`tvm_tirx.script.ir_builder.parser_protocol.lt_`."""
    loc = UNKNOWN_LOC if loc is None else loc
    return _prim_ffi._OpLT(lhs, rhs, loc.loc if isinstance(loc, _base.LocationEntry) else loc)


def le_(lhs: Any, rhs: Any, *, loc: _Loc = None) -> _ir.Expr:
    """Implements :func:`tvm_tirx.script.ir_builder.parser_protocol.le_`."""
    loc = UNKNOWN_LOC if loc is None else loc
    return _prim_ffi._OpLE(lhs, rhs, loc.loc if isinstance(loc, _base.LocationEntry) else loc)


def gt_(lhs: Any, rhs: Any, *, loc: _Loc = None) -> _ir.Expr:
    """Implements :func:`tvm_tirx.script.ir_builder.parser_protocol.gt_`."""
    loc = UNKNOWN_LOC if loc is None else loc
    return _prim_ffi._OpGT(lhs, rhs, loc.loc if isinstance(loc, _base.LocationEntry) else loc)


def ge_(lhs: Any, rhs: Any, *, loc: _Loc = None) -> _ir.Expr:
    """Implements :func:`tvm_tirx.script.ir_builder.parser_protocol.ge_`."""
    loc = UNKNOWN_LOC if loc is None else loc
    return _prim_ffi._OpGE(lhs, rhs, loc.loc if isinstance(loc, _base.LocationEntry) else loc)


def eq_(lhs: Any, rhs: Any, *, loc: _Loc = None) -> _ir.Expr:
    """Implements :func:`tvm_tirx.script.ir_builder.parser_protocol.eq_`."""
    loc = UNKNOWN_LOC if loc is None else loc
    return _prim_ffi._OpEQ(lhs, rhs, loc.loc if isinstance(loc, _base.LocationEntry) else loc)


def ne_(lhs: Any, rhs: Any, *, loc: _Loc = None) -> _ir.Expr:
    """Implements :func:`tvm_tirx.script.ir_builder.parser_protocol.ne_`."""
    loc = UNKNOWN_LOC if loc is None else loc
    return _prim_ffi._OpNE(lhs, rhs, loc.loc if isinstance(loc, _base.LocationEntry) else loc)


__all__ += ["and_", "eq_", "ge_", "gt_", "if_then_else_", "le_", "lt_", "ne_", "not_", "or_"]


_init_exposed_op_api("ir", __name__, wrapper=_auto_emit_void_call)
_init_exposed_op_api("prim", __name__, wrapper=_auto_emit_void_call)
_init_exposed_op_api("tirx", __name__, wrapper=_auto_emit_void_call)
