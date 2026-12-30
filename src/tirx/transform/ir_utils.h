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
 * \file ir_utils.h
 * \brief Helper functions to construct and compose IR nodes.
 */
#ifndef TVM_TIRX_TRANSFORM_IR_UTILS_H_
#define TVM_TIRX_TRANSFORM_IR_UTILS_H_

#include <tvm/ir/function.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/with_context.h>
#include <tvm/runtime/device_api.h>
#include <tvm/sym/int_set.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/layout.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/memory.h>

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tvm {
namespace tirx {

/*! \brief Report a failed host precondition even when optional assertions are disabled. */
inline Stmt Require(const PrimExpr& condition, StringImm kind, StringImm message) {
  auto raise = Call(PrimType::Void(), call_extern_op(),
                    {StringImm("TVMFFIErrorSetRaisedFromCStr"), kind, message},
                    DictAttrs({{"c_header", ffi::String("tvm/ffi/c_api.h")}}));
  return If(
      prim::Not(condition),
      SeqStmt({Evaluate(raise), Evaluate(Call(PrimType::Void(), throw_last_error_op(), {}))}));
}

/*! \brief Distinguish configured kernel launches from legacy packed calls. */
inline bool IsConfiguredKernelCall(const CallObj* call) {
  const auto* attrs = call->attrs.as<CallFFIKernelAttr>();
  return call->op.same_as(call_ffi_kernel_op()) && attrs && !attrs->launch_fields.empty();
}

/*! \brief Lower a kernel call that must use the ordinary packed ABI. */
inline Call LowerPackedKernelCall(Call call) {
  // A qualified CUDA entry may never fall through to a packed function.
  const auto* name = call->args.empty() ? nullptr : call->args[0].as<StringImmObj>();
  if (name && IsConfiguredKernelCall(call.get())) {
    std::string_view symbol(name->value.data(), name->value.size());
    TVM_FFI_CHECK(symbol.find('.') == std::string_view::npos, ValueError)
        << "Qualified CUDA kernel " << name->value << " requires a cuda.cubin module attribute";
  }
  call.CopyOnWrite()->op = call_packed_op();
  return call;
}

/*!
 * \brief Freshen a function and substitute its trailing parameters in the body.
 *
 * Actuals may be duplicated or discarded. Use side-effect-free expressions
 * and parameters that do not occur in the remaining signature or attributes.
 */
Function BindTrailingParams(Function func, const ffi::Array<Expr>& actuals);

/*!
 * \brief Get the type that is passed around TVM ffi::Function API.
 * \param t The original type.
 * \return The corresponding API type.
 */
inline PrimType APIType(const PrimType& t) {
  TVM_FFI_ICHECK(!t.IsVoid()) << "Cannot pass void type through packed API.";
  TVM_FFI_ICHECK_EQ(t.lanes(), 1) << "Cannot pass vector type through packed API.";
  if (t.MatchesCode(DLDataTypeCode::kDLBool, DLDataTypeCode::kDLUInt, DLDataTypeCode::kDLInt)) {
    return PrimType::Int(64);
  }
  TVM_FFI_ICHECK(t.MatchesCode(DLDataTypeCode::kDLFloat, DLDataTypeCode::kDLBfloat));
  return PrimType::Float(64);
}

/*!
 * \brief Convert a IR node to be SSA form.
 * \param stmt The source statement to be converted.
 * \return The converted form.
 */
Stmt ConvertSSA(Stmt stmt);

/*! \brief Give each statement occurrence a distinct identity. Copy even the first
 * occurrence when inserting a tree that can also occur outside this subtree. */
Stmt MakeStmtUnique(Stmt stmt, bool copy_all = false);

}  // namespace tirx
}  // namespace tvm
#endif  // TVM_TIRX_TRANSFORM_IR_UTILS_H_
