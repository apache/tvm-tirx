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
"""Expand finite host choices into ordinary TIRx conditionals."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable

from tvm_tirx import ir, tirx
from tvm_tirx.script.ir_builder.base import IRBuilder
from tvm_tirx.tirx import _ffi_api

from . import ir_builder as T
from .ir_builder.ir import _normalize_prim_type

# TVMStructFieldKind in include/tvm/tirx/op/abi.h. These are ABI field
# identifiers, independent of the platform's C struct offsets.
_SHAPE, _STRIDES, _NDIM = 2, 3, 4
_TYPE_CODE, _TYPE_BITS, _TYPE_LANES = 5, 6, 7
_INT64_ELEMENT = 17


class _Dimensions:
    def __init__(self, view, strides):
        self.view = view
        self.strides = strides

    def __getitem__(self, axis):
        if type(axis) is not int or not -(2**31 - 1) <= axis < 2**31 - 1:
            raise TypeError("TensorView requires a constant integer axis")
        rank = T.bind_(self.view.ndim, name="rank")
        T.assert_(
            rank >= (axis + 1 if axis >= 0 else -axis),
            ("ValueError", ["TensorView axis out of bounds"]),
        )
        index = rank + axis if axis < 0 else axis
        ptr = T.bind_(
            tirx.abi_field_get(
                self.view._handle,
                0,
                _STRIDES if self.strides else _SHAPE,
                ty=ir.PtrType(ir.PrimType("int64")),
            ),
            name="metadata",
        )
        if self.strides:
            T.assert_(T.not_(tirx.isnullptr(ptr)), ("ValueError", ["Missing explicit strides"]))
        return tirx.abi_field_get(ptr, index, _INT64_ELEMENT, ty="int64")


class _DType:
    def __init__(self, handle):
        self.handle = handle

    def key(self):
        # DLPack code, bits, lanes. Construct the key explicitly on either endian.
        def field(kind, ty):
            return T.int64(tirx.abi_field_get(self.handle, 0, kind, ty=ty))

        return (
            field(_TYPE_CODE, "uint8") * (1 << 24)
            + field(_TYPE_BITS, "uint8") * (1 << 16)
            + field(_TYPE_LANES, "uint16")
        )


class TensorView:
    """Borrowed tensor metadata for a packed host function parameter.

    A view can select a specialization by dtype, rank, shape or stride.
    Element access requires the selected template's concrete tensor signature.
    """

    def __init__(self):
        raise TypeError("Use T.TensorView as a host parameter annotation")

    @classmethod
    def _from_param(cls, handle):
        view = object.__new__(cls)
        view._handle = handle
        return view

    @property
    def dtype(self):
        """Runtime element type for T.dispatch."""
        return _DType(self._handle)

    @property
    def ndim(self):
        """Runtime rank."""
        return tirx.abi_field_get(self._handle, 0, _NDIM, ty="int32")

    @property
    def shape(self):
        """Checked dimension access, including negative axes."""
        return _Dimensions(self, False)

    @property
    def strides(self):
        """Checked explicit strides in elements."""
        return _Dimensions(self, True)


def _case_key(selector, value):
    if isinstance(selector, _DType):
        dtype = _normalize_prim_type(value).dtype
        return (dtype.type_code << 24) | (dtype.bits << 16) | dtype.lanes
    if not isinstance(selector, ir.Expr) or not isinstance(selector.ty, ir.PrimType):
        raise TypeError("Expected a dtype or scalar integer selector")
    dtype = selector.ty.dtype
    if str(dtype) == "bool":
        if type(value) is not bool:
            raise TypeError("Expected a boolean case")
        return value
    if dtype.lanes != 1 or dtype.type_code not in (0, 1) or type(value) is not int:
        raise TypeError("Expected scalar integer keys and cases")
    limit = 1 << (dtype.bits - (dtype.type_code == 0))
    if not (-limit if dtype.type_code == 0 else 0) <= value < limit:
        raise ValueError(f"Case {value} is out of range for {dtype}")
    return value


def dispatch(selector, cases: Iterable) -> Callable:
    """Build a scoped host selection over a finite set of constexpr cases.

    Use ``with T.dispatch(x.dtype, types) as DT:`` or tuple keys and tuple
    cases. Only one body executes at runtime. A miss raises a ValueError.
    """
    selectors = selector if isinstance(selector, tuple) else (selector,)
    rows = {}
    for case in cases:
        row = case if isinstance(selector, tuple) else (case,)
        if not isinstance(row, tuple) or not selectors or len(row) != len(selectors):
            raise ValueError("Case must match the selector tuple")
        key = tuple(_case_key(s, v) for s, v in zip(selectors, row))
        if key in rows:
            raise ValueError(f"Duplicate dispatch case {case}")
        rows[key] = row
    if not rows:
        raise ValueError("Dispatch requires at least one case")

    def expand(body):
        keys = [T.bind_(s.key() if isinstance(s, _DType) else s, name="key") for s in selectors]
        _emit_choices(keys, sorted(rows.items()), body)

    return expand


def _emit_choices(keys, rows, body):
    """Share common prefixes and bound IR nesting for large sparse domains."""
    key = keys[0]
    groups = [
        (value, list(group))
        for value, group in itertools.groupby(rows, key=lambda pair: pair[0][0])
    ]

    def emit_group(group):
        if len(keys) == 1:
            body(*group[0][1])
        else:
            _emit_choices(keys[1:], [(k[1:], v) for k, v in group], body)

    def emit_range(lo, hi):
        if hi - lo == 1:
            value, group = groups[lo]
            # A miss must never select the final candidate, even with disable_assert.
            with T.if_(T.ne_(key, key.ty(value))), T.then_():
                T.call_extern(
                    "TVMFFIErrorSetRaisedFromCStr",
                    "ValueError",
                    "Unsupported dispatch key",
                    ty="void",
                    attrs={"c_header": "tvm/ffi/c_api.h"},
                )
                T.throw_last_error()
            emit_group(group)
            return
        mid = (lo + hi) // 2
        if hi - lo == 2:
            value, group = groups[lo]
            with T.if_(T.eq_(key, key.ty(value))):
                with T.then_():
                    emit_group(group)
                with T.else_():
                    emit_range(mid, hi)
        else:
            with T.if_(key < key.ty(groups[mid][0])):
                with T.then_():
                    emit_range(lo, mid)
                with T.else_():
                    emit_range(mid, hi)

    emit_range(0, len(groups))


def emit_specialization(func, args):
    """Freshen a template and bind its inputs in the selected branch."""
    if not IRBuilder.is_in_scope():
        raise TypeError("Call a JIT template inside a host function or use .specialize()")
    unsupported = set(func.attrs.keys()) - {"global_symbol"}
    if unsupported:
        raise ValueError(f"Cannot inline specialization with attributes {sorted(unsupported)}")
    if len(args) != len(func.params):
        raise TypeError("Wrong number of runtime arguments to specialization")
    values = []
    for param, arg in zip(func.params, args):
        if tirx.is_tensor_var(param):
            if not isinstance(arg, TensorView):
                raise TypeError(f"Expected TensorView for {param.name}")
            values.append(arg._handle)
        else:
            if isinstance(param.ty, ir.PrimType) and isinstance(arg, (int, float)):
                arg = param.ty(arg)
            values.append(arg)
    T.emit_(_ffi_api.BindSpecialization(func, values))


def _signature_keys(params):
    """Enumerate comparable fields common to all signatures, in parameter order."""
    for index, variants in enumerate(zip(*params)):
        first = variants[0]
        if not tirx.is_tensor_var(first):
            if any(param.ty != first.ty for param in variants[1:]):
                raise ValueError("Varying argument types require explicit T.dispatch")
            continue
        if any(not tirx.is_tensor_var(v) or len(v.shape) != len(first.shape) for v in variants):
            raise ValueError("Varying argument kinds or ranks require explicit T.dispatch")
        yield index, None, tuple(v.ty.dtype for v in variants)
        for axis, dims in enumerate(zip(*(v.shape for v in variants))):
            if all(isinstance(dim, ir.IntImm) for dim in dims):
                yield index, axis, tuple(int(dim) for dim in dims)


def build_dispatch(template, choices):
    """Infer a separating set of signature fields and reuse scoped dispatch."""
    if not choices or any(
        isinstance(v, str) or not isinstance(v, Iterable) for v in choices.values()
    ):
        raise ValueError("Supply a sequence of values per specialization parameter")
    variants = [
        template.specialize(**dict(zip(choices, row)))
        for row in itertools.product(*choices.values())
    ]
    if not variants:
        raise ValueError("Dispatch requires at least one case")
    signatures = [f.params for f in variants]
    if any(len(s) != len(signatures[0]) for s in signatures):
        raise ValueError("Varying signatures require explicit T.dispatch")
    rows = [()] * len(variants)
    fields = []
    for index, axis, column in _signature_keys(signatures):
        candidates = [(*row, value) for row, value in zip(rows, column)]
        if len(set(candidates)) > len(set(rows)):
            fields.append((index, axis))
            rows = candidates
    implementations = dict(zip(rows, variants))
    if len(implementations) != len(variants):
        raise ValueError("Ambiguous specialization signatures. Use explicit T.dispatch")
    with IRBuilder() as builder, T.function_() as frame:
        T.func_name_(template.func.__name__)
        for param in signatures[0]:
            T.arg_(param.name, TensorView if tirx.is_tensor_var(param) else param.ty)
        args = frame.params
        selectors = tuple(args[i].dtype if dim is None else args[i].shape[dim] for i, dim in fields)
        if selectors:
            dispatch(selectors, rows)(lambda *row: emit_specialization(implementations[row], args))
        else:
            emit_specialization(variants[0], args)
    result = builder.get()
    T.check_well_formed_(result)
    return result
