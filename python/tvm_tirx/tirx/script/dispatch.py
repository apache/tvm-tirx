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
from .ir_builder import _ffi_api as _builder
from .ir_builder.ir import _normalize_prim_type

_FIELDS = _ffi_api.TensorMetadataFields()


class _Dimensions:
    def __init__(self, view, strides):
        self.view = view
        self.strides = strides

    def __getitem__(self, axis):
        if type(axis) is not int or not -(2**31 - 1) <= axis < 2**31 - 1:
            raise TypeError("TensorView requires a constant integer axis")
        _builder.HostSelection([])
        field = _FIELDS["strides" if self.strides else "shape"]
        return tirx.abi_field_get(self.view._handle, axis, field, ty="int64")


class _DType:
    def __init__(self, handle):
        self.handle = handle

    def key(self):
        # DLPack code, bits, lanes. Construct the key explicitly on either endian.
        def field(kind, ty):
            return T.int64(tirx.abi_field_get(self.handle, 0, kind, ty=ty))

        return (
            field(_FIELDS["code"], "uint8") * (1 << 24)
            + field(_FIELDS["bits"], "uint8") * (1 << 16)
            + field(_FIELDS["lanes"], "uint16")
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
        _builder.HostSelection([])
        return tirx.abi_field_get(self._handle, 0, _FIELDS["ndim"], ty="int32")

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
        _builder.HostSelection([s for s in selectors if not isinstance(s, _DType)])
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
            T.emit_(
                _ffi_api.Require(
                    T.eq_(key, key.ty(value)), "ValueError", "Unsupported dispatch key"
                )
            )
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


def emit_specialization(func, args, captures=()):
    """Freshen a template and bind its inputs in the selected branch."""
    if not IRBuilder.is_in_scope():
        raise TypeError("Call a JIT template inside a host function or use .specialize()")
    if len(args) + len(captures) != len(func.params):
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
    _check_attributes(func, values)
    T.emit_(_ffi_api.BindSpecialization(func, values, captures))


def _check_attributes(func, values):
    unsupported = set(func.attrs.keys()) - {"global_symbol", "tirx.dispatch_key_params"}
    if unsupported:
        raise ValueError(f"Cannot inline specialization with attributes {sorted(unsupported)}")
    # Remap a nested local selector to the enclosing entry's actual parameter.
    keys = func.attrs.get("tirx.dispatch_key_params", ())
    _builder.HostSelection([values[i] for i in keys])


def _emit_group(args, axes, variants):
    """Share only common constraints proven by the binder for this dtype group."""
    if not axes:
        emit_specialization(variants[()], args)
        return
    if len(variants) > 1:
        values = [a._handle if isinstance(a, TensorView) else a for a in args]
        for func in variants.values():
            _check_attributes(func, values)
        bound = _ffi_api.TryBindGroup(list(variants.values()), values, list(zip(*variants)))
        if bound is not None:
            prefix, selectors, bodies = bound
            T.emit_(prefix)
            leaves = dict(zip(variants, bodies))
            dispatch(tuple(selectors), variants)(lambda *row: T.emit_(leaves[row]))
            return
    selectors = tuple(args[i].shape[axis] for i, axis in axes)
    dispatch(selectors, variants)(lambda *row: emit_specialization(variants[row], args))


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
    builders = {}
    try:
        variants = [
            template._specialize(dict(zip(choices, row)), builders)
            for row in itertools.product(*choices.values())
        ]
    finally:
        builders.clear()
    if not variants:
        raise ValueError("Dispatch requires at least one case")
    signatures = [f.params for f in variants]
    if any(len(s) != len(signatures[0]) for s in signatures):
        raise ValueError("Varying signatures require explicit T.dispatch")
    rows = [()] * len(variants)
    fields = []
    for index, axis, column in sorted(
        _signature_keys(signatures), key=lambda item: item[1] is not None
    ):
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
        dtypes = tuple(args[i].dtype for i, axis in fields if axis is None)
        groups = {}
        for row, func in implementations.items():
            groups.setdefault(row[: len(dtypes)], {})[row[len(dtypes) :]] = func
        axes = fields[len(dtypes) :]
        if dtypes:
            dispatch(dtypes, groups)(lambda *row: _emit_group(args, axes, groups[row]))
        else:
            _emit_group(args, axes, groups[()])
    result = builder.get()
    T.check_well_formed_(result)
    return result
