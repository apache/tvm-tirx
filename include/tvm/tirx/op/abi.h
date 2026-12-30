/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file tvm/tirx/op/abi.h
 * \brief Abi operations for TIRx.
 */
#ifndef TVM_TIRX_OP_ABI_H_
#define TVM_TIRX_OP_ABI_H_

#include <tvm/ir/attrs.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>

namespace tvm {
namespace tirx {

/*!
 * \brief Call an external C function with argument and result types supplied by the caller.
 *
 * Arguments, in order:
 * - args[0]: func_name, The function name.
 * - args[1...]: args, trailing Expr operands.
 */
TVM_TIRX_DLL const Op& call_extern_op();

/*!
 * \brief Call a pure external C function with types supplied by the caller.
 *
 * Arguments, in order:
 * - args[0]: func_name, The function name.
 * - args[1...]: args, trailing Expr operands.
 */
TVM_TIRX_DLL const Op& call_pure_extern_op();

/*!
 * \brief Invoke an LLVM intrinsic.
 *
 * Arguments, in order:
 * - args[0]: intrin_id, The intrinsic identifier.
 * - args[1...]: args, trailing Expr operands.
 */
TVM_TIRX_DLL const Op& call_llvm_intrin_op();

/*!
 * \brief Invoke a pure LLVM intrinsic.
 *
 * Arguments, in order:
 * - args[0]: intrin_id, The intrinsic identifier.
 * - args[1...]: args, trailing Expr operands.
 */
TVM_TIRX_DLL const Op& call_llvm_pure_intrin_op();

/*!
 * \brief Invoke a pure GLSL450 SPIR-V intrinsic.
 *
 * Arguments, in order:
 * - args[0]: intrin_id, The intrinsic identifier.
 * - args[1...]: args, trailing PrimExpr operands.
 */
TVM_TIRX_DLL const Op& call_spirv_pure_glsl450_op();

enum TVMStructFieldKind : int {
  // DLTensor fields
  kDLTensorAddr,
  kDLTensorData,
  kDLTensorShape,
  kDLTensorStrides,
  kDLTensorNDim,
  kDLTensorTypeCode,
  kDLTensorTypeBits,
  kDLTensorTypeLanes,
  kDLTensorByteOffset,
  kDLTensorDeviceId,
  kDLTensorDeviceType,
  kDLTensorKindBound_,
  // TVMValue field
  kTVMValueContent,
  kTVMFFIAnyTypeIndex,
  kTVMFFIAnyZeroPadding,
  kTVMFFIAnyUnionValue,
  kTVMValueKindBound_,
  // Generic int64 array element access: ((int64_t*)buf)[index]
  kInt64ArrayElem,
  // Whole borrowed TVMFFIAny / nullable object-handle array elements. Stores
  // copy bits only: ownership acquisition, transfer and clearing are explicit.
  kTVMFFIAnyValue,
  kTVMFFIObjectHandle,
  // Type tag in the header of a concrete TVMFFIObject.
  kTVMFFIObjectTypeIndex,
};

/*!
 * \brief Read a runtime structure field.
 *
 * Arguments, in order:
 * - args[0]: arr, The array.
 * - args[1]: index, The index.
 * - args[2]: field, The field index.
 */
TVM_TIRX_DLL const Op& abi_field_get_op();

/*!
 * \brief Write a runtime structure field.
 *
 * Arguments, in order:
 * - args[0]: arr, The array.
 * - args[1]: index, The index.
 * - args[2]: field, The field index.
 * - args[3]: value, The value to use.
 */
TVM_TIRX_DLL const Op& abi_field_set_op();

/*!
 * \brief Raise the last runtime error and return -1 after registered frame cleanup.
 */
TVM_TIRX_DLL const Op& throw_last_error_op();

/*!
 * \brief Allocate count null object-handle slots and register full error cleanup.
 * Count is a nonnegative integer constant. Bind the returned pointer in the
 * function's declaration prefix, at most once per frame kind. Storage is local
 * to the invocation and lives until return; no conditional/nested declarations.
 */
TVM_TIRX_DLL const Op& alloc_object_frame_op();

/*!
 * \brief Allocate count ABI TVMFFIAny slots initialized to valid None values.
 * Has the same placement and lifetime contract as alloc_object_frame.
 */
TVM_TIRX_DLL const Op& alloc_any_frame_op();

/*!
 * \brief Release and clear object slot ptr[index], accepting an empty slot.
 * Ptr addresses a live object-handle array; index is an in-bounds element index.
 * The slot is cleared before release. The operation mutates memory and reference
 * counts, never throws across generated code, and propagates runtime errors via
 * the function's status ABI with full frame cleanup.
 */
TVM_TIRX_DLL const Op& drop_object_slot_op();

/*!
 * \brief Release and clear a TVMFFIAny slot to valid None, including its payload.
 * Ptr addresses a live Any array; index is an in-bounds element index. Empty and
 * primitive values need no release. Other contracts match drop_object_slot.
 */
TVM_TIRX_DLL const Op& drop_any_slot_op();

/*!
 * \brief Check whether a runtime type index names an object class or one of its subclasses.
 *
 * Type indices of dynamic classes differ between processes, so the generated code looks up
 * the type key on first use and caches the result. An unregistered key propagates an error
 * through the function's status ABI with full frame cleanup.
 *
 * Arguments, in order:
 * - args[0]: expected_type_key, StringImm key of the expected class.
 * - args[1]: type_index, Type index stored in a TVMFFIAny or an object header.
 */
TVM_TIRX_DLL const Op& is_object_instance_op();

/*!
 * \brief Promote a borrowed Any value or string literal into the empty slot ptr[index].
 * Ptr addresses a live Any array; index is an in-bounds element index. The
 * destination must contain valid None and be owned by the caller or a cleanup frame.
 * Retains object values and materializes borrowed strings/bytes through the
 * ordinary FFI conversion. On success the slot owns the value and must be
 * transferred or dropped. On failure full frame cleanup covers the destination.
 * Mutates memory/reference counts and propagates errors through the status ABI.
 */
TVM_TIRX_DLL const Op& retain_any_slot_op();

/*!
 * \brief Allocate stack storage for runtime values.
 *
 * Arguments, in order:
 * - args[0]: dtype_str, The data type name.
 * - args[1]: num, The number of entries.
 */
TVM_TIRX_DLL const Op& stack_alloca_op();

/*!
 * \brief Construct a stack-allocated shape tuple.
 *
 * Arguments, in order:
 * - args[0...]: args, trailing IntExpr operands.
 */
TVM_TIRX_DLL const Op& stack_make_shape_op();

/*!
 * \brief Construct a stack-allocated DLTensor.
 *
 * Arguments, in order:
 * - args[0]: data, The input data.
 * - args[1]: shape, The shape.
 * - args[2]: strides, The strides.
 * - args[3]: ndim, The number of dimensions.
 * - args[4]: arr_dtype, The array data type.
 * - args[5]: elem_offset, The element offset.
 */
TVM_TIRX_DLL const Op& stack_make_dltensor_op();

/*!
 * \brief Invoke a runtime packed function.
 *
 * Arguments, in order:
 * - args[0]: func_name, The function name.
 * - args[1...]: args, trailing Expr operands.
 */
TVM_TIRX_DLL const Op& call_packed_op();

/*! \brief Store a packed wrapper result and yield the integer success status.
 * Used as the operand of Return until LowerFFIABI selects copy or ownership transfer.
 */
TVM_TIRX_DLL const Op& store_return_op();

/*! \brief Launch metadata for call_ffi_kernel. */
struct CallFFIKernelAttr : public AttrsObj {
  /*!
   * \brief Ordered launch tags describing the suffix of the call arguments.
   *
   * The first call argument is the kernel symbol, followed by kernel operands
   * and launch values. Flag-only tags consume no value; dynamic shared-memory
   * bytes, when present, are last. Runtime expressions remain in Call.args.
   */
  ffi::Array<ffi::String> launch_params;
  /*! \brief CUDA configuration field names, one per trailing operand. */
  ffi::Array<ffi::String> launch_fields;
  /*! \brief Exact number of device parameters, excluding symbol and launch operands. */
  int64_t num_kernel_args{-1};
  /*! \brief Compile-time CUDA kernel requirements. */
  ffi::Map<ffi::String, int64_t> kernel_attrs;

  static void RegisterReflection();
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tirx.CallFFIKernelAttr", CallFFIKernelAttr, AttrsObj);
};

/*!
 * \brief Launch a kernel using the packed-function argument convention.
 *
 * Arguments are the kernel symbol, kernel operands, then launch values.
 * CallFFIKernelAttr::launch_params describes the launch-value suffix.
 * Host backends may consume this call directly or lower it to call_packed.
 */
TVM_TIRX_DLL const Op& call_ffi_kernel_op();

/*!
 * \brief Invoke a C packed function.
 *
 * Arguments, in order:
 * - args[0]: func_name, The function name.
 * - args[1...]: args, trailing Expr operands.
 */
TVM_TIRX_DLL const Op& call_cpacked_op();

/*!
 * \brief Invoke a packed function using an explicit argument stack.
 *
 * Arguments, in order:
 * - args[0]: func_name, The function name.
 * - args[1]: args_stack, The argument stack.
 * - args[2]: begin, The start index.
 * - args[3]: end, The end index.
 * - args[4]: res_stack, The TVMFFIAny result storage.
 * - args[5]: res_index, The result element index (not a byte offset).
 * The destination must be empty and distinct from live arguments. When args_stack
 * and res_stack are the same operand, the call clears its result cell on failure.
 * Otherwise the caller provides cleanup for any partial output.
 */
TVM_TIRX_DLL const Op& call_packed_lowered_op();

/*!
 * \brief Invoke a C packed function using an explicit argument stack.
 *
 * Arguments, in order:
 * - args[0]: func_name, The function name.
 * - args[1]: args_stack, The argument stack.
 * - args[2]: begin, The start index.
 * - args[3]: end, The end index.
 * - args[4]: res_stack, The TVMFFIAny result storage.
 * - args[5]: res_index, The result element index (not a byte offset).
 * The destination must be empty and distinct from live arguments. When args_stack
 * and res_stack are the same operand, the call clears its result cell on failure.
 * Otherwise the caller provides cleanup for any partial output.
 */
TVM_TIRX_DLL const Op& call_cpacked_lowered_op();

}  // namespace tirx
}  // namespace tvm

#endif  // TVM_TIRX_OP_ABI_H_
