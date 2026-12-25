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
"""CUDA TVMScript namespaces."""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass as _dataclass

from tvm_tirx import ir as _ir
from tvm_tirx.backend.cuda import op as _cuda_op
from tvm_tirx.ir._expose_api import _init_exposed_op_api, _make_op_api
from tvm_tirx.script.ir_builder.base import auto_emit_void_call as _auto_emit_void_call

from . import layout as layout
from .axis import Axis as Axis
from .backend_config import BackendConfig as BackendConfig
from .lang.host import driver as driver
from .lang.host import driver_call as driver_call
from .lang.host import record_event as record_event
from .lang.host import runtime as runtime
from .lang.host import runtime_call as runtime_call
from .lang.host import wait_event as wait_event
from .launch import AccessPolicyWindow as AccessPolicyWindow
from .launch import KernelAttributes as KernelAttributes
from .launch import LaunchCompletionEvent as LaunchCompletionEvent
from .launch import LaunchConfig as LaunchConfig
from .launch import MemSyncDomainMap as MemSyncDomainMap
from .launch import ProgrammaticEvent as ProgrammaticEvent
from .launch._impl import stream as stream
from .ptx.engine import PTXNamespace as _PTXNamespace
from .ptx.engine import _InstrChain
from .thread_scope import ThreadScope as ThreadScope
from .tile.instructions import make_namespace as _make_tensor_namespace

# pylint: disable=protected-access


def default_stream():
    """Select CUDA's null stream explicitly, even when TVM-FFI has a current stream."""
    from tvm_tirx.script import tirx as T

    return T.reinterpret(T.uint64(0), ty="handle")


def _kernel_arg(kernel, index, arg):
    from tvm_tirx.tirx import TensorType, is_tensor_var

    if isinstance(arg, _ir.TensorRegion):
        raise TypeError(f"{kernel} argument {index} is a region. Pass an explicit pointer.")
    if isinstance(arg, _ir.Expr) and isinstance(arg.ty, TensorType):
        if not is_tensor_var(arg):
            raise TypeError(
                f"{kernel} argument {index} must be bound to a tensor variable. "
                "Pass the variable or an explicit pointer."
            )
        if arg.ty.scope.name != "global" or not arg.ty.has_default_layout():
            raise TypeError(
                f"{kernel} argument {index} requires a compact global tensor with zero origin. "
                "Pass an explicit pointer for other layouts."
            )
        return arg.data
    return arg


def _kernel_name(kernel):
    if not (
        isinstance(kernel, str)
        and kernel.isascii()
        and all(part.isidentifier() for part in kernel.split(".", 1))
    ):
        raise ValueError(f"Expected CUDA kernel symbol 'kernel' or 'cubin.kernel', got {kernel!r}")
    return kernel


@_dataclass(frozen=True)
class _Kernel:
    name: str
    args: tuple[str, ...]

    def check(self, operands):
        if len(operands) != len(self.args):
            raise TypeError(f"{self.name} expects {len(self.args)} arguments, got {len(operands)}")
        for index, (arg, expected) in enumerate(zip(operands, self.args), 1):
            ty = arg.ty
            actual = "handle" if isinstance(ty, _ir.PtrType) else str(getattr(ty, "dtype", ty))
            if actual != expected:
                raise TypeError(f"{self.name} argument {index} expects {expected}, got {actual}")


def kernel(name: str, *, args):
    """Declare the expected external ABI for a named kernel, without loading an image."""
    allowed = {
        "handle",
        "float16",
        "bfloat16",
        "float32",
        "float64",
        *(f"{kind}{bits}" for kind in ("int", "uint") for bits in (8, 16, 32, 64)),
    }
    if not isinstance(args, (tuple, list)) or any(
        not isinstance(ty, str) or ty not in allowed for ty in args
    ):
        raise TypeError(f"{name} expects a sequence of CUDA ABI type names, got {args!r}")
    return _Kernel(_kernel_name(name), tuple(args))


def launch(
    kernel: str | _Kernel, grid, block, args=(), *, stream=None, dynamic_smem_bytes=None, **options
):
    """Launch a named CUDA kernel from host TVMScript.

    A reference from ``T.cuda.kernel`` checks the argument ABI during construction.
    Each of ``grid`` and ``block`` accepts an integer expression or a tuple of
    one to three expressions in x, y, z order. Missing dimensions default to 1.
    Pass a tuple or list in kernel ABI order. Compact global tensor variables
    with zero origin pass their data pointers. Scalar widths are preserved. For example,
    ``T.cuda.launch("add_one", T.ceildiv(n, threads), threads, (x, y, n))``.

    Pass additional launch fields by keyword. Direct cubin launches support
    ``stream`` and ``dynamic_smem_bytes``. Set ``cuda.cubin`` on
    the IRModule to raw bytes or a map from symbols to bytes. Use ``"symbol.kernel"``
    to select an image. With one image the kernel name alone is sufficient.
    """
    from tvm_ffi import Array

    from tvm_tirx.script.ir_builder.stmt import unpack_
    from tvm_tirx.tirx.op import call_ffi_kernel

    ref = kernel if isinstance(kernel, _Kernel) else None
    kernel = ref.name if ref else _kernel_name(kernel)
    try:
        config = LaunchConfig(
            grid=unpack_(grid),
            block=unpack_(block),
            stream=stream,
            dynamic_smem_bytes=dynamic_smem_bytes,
            **options,
        )
    except (TypeError, ValueError) as err:
        raise type(err)(f"Invalid launch for {kernel}. {err}") from None
    args = unpack_(args)
    if not isinstance(args, tuple | list | Array):
        raise TypeError(f"{kernel} expects an argument sequence. Use (arg,) for one argument.")
    operands = [_kernel_arg(kernel, i, arg) for i, arg in enumerate(args, 1)]
    call = call_ffi_kernel(kernel, *operands, launch=config)
    if ref is not None:
        # Check the converted IR operands, excluding the symbol and launch fields.
        ref.check(call.args[1 : 1 + len(operands)])
    return call


class _CpAsyncRaw:
    """The raw cp.async node's printer surface."""

    def __init__(self):
        # Legacy variant: takes (dst_ptr, dst_offset, src_ptr, src_offset,
        # cp_size). Offsets are folded into the pointers; lowers through the
        # raw op below.
        self.legacy = _auto_emit_void_call(_cuda_op.ptx_cp_async_legacy)
        op = _ir.Op.get("tirx.s_tir.cp_async_raw")
        self._construct = _auto_emit_void_call(_make_op_api(op, __name__))

    def __call__(self, *args, **kwds):
        return self._construct(*args, **kwds)


class STIRNamespace:
    """Nodes the s_tir pipeline's own passes build.

    Nothing here is meant to be written by hand: ``InjectPTXAsyncCopy``
    constructs these, later passes match on them, and
    codegen turns them into asm. They have a script spelling only so printed
    IR round-trips.
    """

    def __init__(self):
        self.cp_async_raw = _CpAsyncRaw()


class PTXLegacyNamespace:
    """Apache-compatible spellings of instructions the dialect already covers.

    They take the historical argument order and are pattern-matched by the
    passes that lower them, which is why they are not simply deleted: tests
    inherited from upstream still write them.
    """

    def __init__(self):
        # Same lowered asm as T.ptx.mma, but the accumulator doubles as the
        # destination and the offsets are explicit.
        self.mma = _auto_emit_void_call(_cuda_op.ptx_legacy_mma)
        # (trans, num, dtype, local_ptr, local_offset, smem_ptr, smem_offset)
        self.ldmatrix = _auto_emit_void_call(_cuda_op.ptx_legacy_ldmatrix)


class CudaWgmmaNamespace:
    """WGMMA companions that are not PTX instructions (pure-C / empty-asm helpers)."""

    def __init__(self):
        self.noop_barrier = _auto_emit_void_call(_cuda_op.wgmma_noop_barrier)
        self.encode_matrix_descriptor = _auto_emit_void_call(
            _cuda_op.wgmma_encode_matrix_descriptor
        )


class CudaTcgen05Namespace:
    """tcgen05 companions that are not PTX instructions (pure-C descriptor packers)."""

    def __init__(self):
        self.encode_matrix_descriptor = _auto_emit_void_call(
            _cuda_op.tcgen05_encode_matrix_descriptor
        )
        self.encode_instr_descriptor = _auto_emit_void_call(
            _make_op_api(_ir.Op.get("tirx.cuda.tcgen05_encode_instr_descriptor"), __name__)
        )
        self.encode_instr_descriptor_block_scaled = _auto_emit_void_call(
            _make_op_api(
                _ir.Op.get("tirx.cuda.tcgen05_encode_instr_descriptor_block_scaled"), __name__
            )
        )


class IketNamespace:
    """Frontend-only NVIDIA IKET annotations."""

    def __init__(self):
        self.mark = _auto_emit_void_call(_cuda_op.iket_mark)
        self.range_start = _auto_emit_void_call(_cuda_op.iket_range_start)
        self.range_end = _auto_emit_void_call(_cuda_op.iket_range_end)
        self.range_push = _auto_emit_void_call(_cuda_op.iket_range_push)
        self.range_pop = _auto_emit_void_call(_cuda_op.iket_range_pop)
        self.sentinel_token = _auto_emit_void_call(_cuda_op.iket_sentinel_token)
        self.official_event = _auto_emit_void_call(_cuda_op.iket_official_event)


TensorMapEncodeTiledAttr = _cuda_op.TensorMapEncodeTiledAttr
TCGen05InstrDescriptorAttrs = _cuda_op.TCGen05InstrDescriptorAttrs
TCGen05InstrDescriptorBlockScaledAttrs = _cuda_op.TCGen05InstrDescriptorBlockScaledAttrs

iket = IketNamespace()
wgmma = CudaWgmmaNamespace()
tcgen05 = CudaTcgen05Namespace()
warp_sum = _auto_emit_void_call(_cuda_op.warp_sum)
warp_max = _auto_emit_void_call(_cuda_op.warp_max)
warp_min = _auto_emit_void_call(_cuda_op.warp_min)
cta_sum = _auto_emit_void_call(_cuda_op.cta_sum)
cta_max = _auto_emit_void_call(_cuda_op.cta_max)
cta_min = _auto_emit_void_call(_cuda_op.cta_min)
func_call = _auto_emit_void_call(_cuda_op.func_call)
sm100_2sm_leader_smem_addr = _auto_emit_void_call(_cuda_op.sm100_2sm_leader_smem_addr)
timer_init = _auto_emit_void_call(_cuda_op.timer_init)
timer_start = _auto_emit_void_call(_cuda_op.timer_start)
timer_end = _auto_emit_void_call(_cuda_op.timer_end)
timer_finalize = _auto_emit_void_call(_cuda_op.timer_finalize)
bmma_sync = _auto_emit_void_call(_cuda_op.bmma_sync)
atomic_add = _auto_emit_void_call(_cuda_op.atomic_add)
atomic_cas = _auto_emit_void_call(_cuda_op.atomic_cas)
cta_reduce = _auto_emit_void_call(_cuda_op.cta_reduce)
mov_sreg = _auto_emit_void_call(_cuda_op.mov_sreg)
wait_until = _auto_emit_void_call(_cuda_op.wait_until)
warp_reduce = _auto_emit_void_call(_cuda_op.warp_reduce)


tile = _make_tensor_namespace()
tile.apply = _auto_emit_void_call(tile.apply)
tile.ewise = _auto_emit_void_call(tile.ewise)


class NVSHMEMNamespace:
    """The NVSHMEM intrinsics submodule."""

    def __init__(self):
        self.my_pe = _auto_emit_void_call(_cuda_op.nvshmem_my_pe)
        self.n_pes = _auto_emit_void_call(_cuda_op.nvshmem_n_pes)
        self.signal_op = _auto_emit_void_call(_cuda_op.nvshmem_signal_op)
        self.wait_until = _auto_emit_void_call(_cuda_op.nvshmem_wait_until)
        self.quiet = _auto_emit_void_call(_cuda_op.nvshmem_quiet)
        self.fence = _auto_emit_void_call(_cuda_op.nvshmem_fence)
        self.barrier_all = _auto_emit_void_call(_cuda_op.nvshmem_barrier_all)
        self.getmem_nbi = NVSHMEMGetMemNBINamespace()
        self.putmem_nbi = NVSHMEMPutMemNBINamespace()
        self.putmem_signal_nbi = NVSHMEMPutMemSignalNBINamespace()
        # Canonical Op names are also exposed directly for reconstruction.
        for name in ("getmem_nbi", "putmem_nbi", "putmem_signal_nbi"):
            for scope in ("warp", "block"):
                setattr(
                    self,
                    f"{name}_{scope}",
                    getattr(getattr(self, name), scope),
                )


class NVSHMEMGetMemNBINamespace:
    """The NVSHMEM GetMemNBI intrinsics submodule."""

    def __init__(self):
        self.warp = _auto_emit_void_call(_cuda_op.nvshmem_getmem_nbi_warp)
        self.block = _auto_emit_void_call(_cuda_op.nvshmem_getmem_nbi_block)

    @_auto_emit_void_call
    def __call__(self, *args, **kwds):
        return _cuda_op.nvshmem_getmem_nbi(*args, **kwds)

    # __call__ corresponds to nvshmem_getmem_nbi


class NVSHMEMPutMemNBINamespace:
    """The NVSHMEM PutMemNBI intrinsics submodule."""

    def __init__(self):
        self.warp = _auto_emit_void_call(_cuda_op.nvshmem_putmem_nbi_warp)
        self.block = _auto_emit_void_call(_cuda_op.nvshmem_putmem_nbi_block)

    @_auto_emit_void_call
    def __call__(self, *args, **kwds):
        return _cuda_op.nvshmem_putmem_nbi(*args, **kwds)

    # __call__ corresponds to nvshmem_putmem_nbi


class NVSHMEMPutMemSignalNBINamespace:
    """The NVSHMEM PutMemSignalNBI intrinsics submodule."""

    def __init__(self):
        self.warp = _auto_emit_void_call(_cuda_op.nvshmem_putmem_signal_nbi_warp)
        self.block = _auto_emit_void_call(_cuda_op.nvshmem_putmem_signal_nbi_block)

    @_auto_emit_void_call
    def __call__(self, *args, **kwds):
        return _cuda_op.nvshmem_putmem_signal_nbi(*args, **kwds)

    # __call__ corresponds to nvshmem_putmem_signal_nbi


class _ScriptInstrChain(_InstrChain):
    """Preserve PTX instruction metadata while emitting script calls."""

    __slots__ = ()

    def __getattr__(self, name):
        return _ScriptInstrChain(super().__getattr__(name)._cands)

    __call__ = _auto_emit_void_call(_InstrChain.__call__)


class PTXNamespace(_PTXNamespace):
    """Script-facing PTX chains, also valid as tile instruction operands."""

    def _family(self, token):
        chain = super()._family(token)
        return None if chain is None else _ScriptInstrChain(chain._cands)


if _typing.TYPE_CHECKING:
    # The operator names installed below are only known at runtime.
    def __getattr__(name: str) -> _typing.Any: ...


_init_exposed_op_api("tirx.cuda", __name__, wrapper=_auto_emit_void_call)
