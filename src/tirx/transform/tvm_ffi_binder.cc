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
 * \file tvm_ffi_binder.cc
 * \brief Helper utility to match and bind packed function arguments.
 */
#include "tvm_ffi_binder.h"

#include <tvm/ffi/c_api.h>
#include <tvm/ffi/cast.h>
#include <tvm/ffi/extra/structural_mutate.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr_functor.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/device_api.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/memory.h>

#include <algorithm>

#include "ir_utils.h"

namespace tvm {
namespace tirx {
using namespace tvm::prim;
using tvm::prim::cast;

using ffi::reflection::AccessPath;
using ffi::reflection::AccessStep;

// ============================================================
// Constructor
// ============================================================

TVMFFIABIBuilder::TVMFFIABIBuilder(const ffi::String& func_name, const ffi::Array<Var>& params,
                                   const Var& v_packed_args, const Var& v_num_packed_args,
                                   const PrimExpr& device_type, const PrimExpr& device_id)
    : TVMFFIABIBuilder(func_name, params, device_type, device_id) {
  v_packed_args_ = v_packed_args;
  // Emit argument count check (early check — must execute before any loads)
  int num_args = static_cast<int>(params.size());
  EmitAssert(v_num_packed_args.as_or_throw<PrimExpr>() == num_args, "TypeError",  //
             "Expected ", std::to_string(num_args), " arguments", when_calling_imm_, sig_imm_, "`");

  // Emit null-pointer check for packed args (early check)
  if (num_args > 0) {
    EmitAssert(!Call(PrimType::Bool(), tirx::isnullptr_op(), ffi::Array<Expr>{v_packed_args})
                    .as_or_throw<PrimExpr>(),
               "TypeError",  //
               "args pointer is NULL", when_calling_imm_, sig_imm_, "`");
  }
}

TVMFFIABIBuilder::TVMFFIABIBuilder(const ffi::String& func_name, const ffi::Array<Var>& params,
                                   const PrimExpr& device_type, const PrimExpr& device_id)
    : func_name_(func_name), params_(params), device_type_(device_type), device_id_(device_id) {
  // Build function signature string
  std::ostringstream os;
  os << func_name << "(";
  for (size_t i = 0; i < params.size(); ++i) {
    if (i > 0) os << ", ";
    Var param = params[i];
    if (auto buf = param.as<TensorVar>()) {
      std::string buf_name = buf.value()->name;
      os << buf_name << ": Tensor([";
      for (size_t j = 0; j < buf.value().shape().size(); ++j) {
        if (j > 0) os << ", ";
        std::ostringstream shape_os;
        if (auto var = buf.value().shape()[j].as<PrimVar>()) {
          shape_os << ((*var)->name.empty() ? "v" : (*var)->name.c_str());
        } else {
          shape_os << buf.value().shape()[j];
        }
        os << shape_os.str();
      }
      os << "], " << buf.value().dtype()->dtype << ")";
      param_names_[static_cast<int>(i)] = buf_name;
    } else {
      os << param->name << ": ";
      if (const auto* prim_type = param->ty.as<PrimTypeObj>()) {
        os << prim_type->dtype;
      } else {
        os << param->ty;
      }
      param_names_[static_cast<int>(i)] = param->name;
    }
  }
  os << ")";
  func_signature_ = os.str();
  sig_imm_ = StringImm(func_signature_);
}

// ============================================================
// EmitTypeIndexCheck
// ============================================================

void TVMFFIABIBuilder::EmitTypeIndexCheck(int param_index, const PrimExpr& cond,
                                          const std::string& expected_type) {
  EmitAssert(cond, "TypeError",  //
             "Mismatched type on argument #", std::to_string(param_index), when_calling_imm_,
             sig_imm_, "`,\n  expected ", expected_type);
}

// ============================================================
// RenderAccessPath
// ============================================================

ffi::String TVMFFIABIBuilder::RenderAccessPath(const ffi::reflection::AccessPath& path) const {
  ffi::Array<AccessStep> steps = path->ToSteps();
  std::ostringstream os;
  bool first_printed = false;
  bool consumed_root_array_item = false;
  for (size_t i = 0; i < steps.size(); ++i) {
    const AccessStep& step = steps[i];
    if (step->kind == ffi::reflection::AccessKind::kAttr) {
      std::string field_name = step->key.cast<ffi::String>();
      if (!first_printed) {
        os << field_name;
        first_printed = true;
      } else {
        os << "." << field_name;
      }
    } else if (step->kind == ffi::reflection::AccessKind::kArrayItem) {
      int64_t index = step->key.cast<int64_t>();
      if (!first_printed && !consumed_root_array_item) {
        consumed_root_array_item = true;
        if (i + 1 < steps.size() && steps[i + 1]->kind == ffi::reflection::AccessKind::kAttr) {
          continue;
        }
        auto it = param_names_.find(static_cast<int>(index));
        if (it != param_names_.end()) {
          os << it->second;
          first_printed = true;
        }
      } else {
        os << "[" << index << "]";
      }
    } else if (step->kind == ffi::reflection::AccessKind::kMapItem) {
      os << "[" << step->key << "]";
    }
  }
  return os.str();
}

// ============================================================
// GetParamIndex
// ============================================================

int TVMFFIABIBuilder::GetParamIndex(const ffi::reflection::AccessPath& path) const {
  ffi::Array<AccessStep> steps = path->ToSteps();
  if (steps.size() >= 1 && steps[0]->kind == ffi::reflection::AccessKind::kArrayItem) {
    return static_cast<int>(steps[0]->key.cast<int64_t>());
  }
  return -1;
}

// ============================================================
// BindScalar (scalar bind with ffi::reflection::AccessPath)
// ============================================================

bool TVMFFIABIBuilder::BindScalar(const PrimExpr& arg, const PrimExpr& value,
                                  const ffi::reflection::AccessPath& path, bool with_lets) {
  TVM_FFI_ICHECK(arg.ty() == value.ty());
  if (arg.as<VarObj>()) {
    Var v_arg = arg.as_or_throw<Var>();
    auto it = var_defs_.find(v_arg.get());
    if (it == var_defs_.end()) {
      // First bind: define the variable
      if (with_lets) {
        var_defs_.emplace(v_arg.get(), VarDefInfo{arg, path});
        init_nest_.emplace_back(Bind(v_arg, value));
      } else {
        var_defs_.emplace(v_arg.get(), VarDefInfo{value, path});
      }
      return true;
    } else {
      // Duplicate bind: create rich assertion with both paths
      PrimExpr prev_value = it->second.value.as_or_throw<PrimExpr>();
      PrimExpr scond = analyzer_->Simplify(prev_value == value);
      if (IsZero(scond)) {
        TVM_FFI_THROW(InternalError) << "Bind have an unmet assertion: " << prev_value
                                     << " == " << value << " at " << RenderAccessPath(path);
      }
      if (!IsOne(scond)) {
        ffi::String current_path_str = RenderAccessPath(path);
        ffi::String first_path_str = RenderAccessPath(it->second.first_def_path);
        int param_index = GetParamIndex(path);
        ffi::Array<StringImm> parts;
        parts.push_back(StringImm("Mismatched "));
        parts.push_back(StringImm(current_path_str));
        if (param_index >= 0) {
          parts.push_back(StringImm(" on argument #"));
          parts.push_back(StringImm(std::to_string(param_index)));
        }
        parts.push_back(when_calling_imm_);
        parts.push_back(sig_imm_);
        if (!first_path_str.empty() && first_path_str != current_path_str) {
          parts.push_back(StringImm("`,\n  expected to match "));
          parts.push_back(StringImm(first_path_str));
        } else {
          parts.push_back(StringImm("`,\n  expected matching value"));
        }
        asserts_.emplace_back(AssertStmt(scond, StringImm("ValueError"), parts));
      }
    }
  } else {
    // Non-Var expression (e.g. batch_size + 1): defer assertion to Finalize()
    // so display-var substitution can render human-readable names.
    PrimExpr scond = analyzer_->Simplify(arg == value);
    if (IsZero(scond)) {
      TVM_FFI_THROW(InternalError) << "Bind have an unmet assertion: " << arg << " == " << value
                                   << " at " << RenderAccessPath(path);
    }
    if (!IsOne(scond)) {
      pending_const_asserts_.push_back({scond, path, arg});
    }
  }
  return false;
}

bool TVMFFIABIBuilder::TryBindLinearIntExpr(const PrimExpr& arg, const PrimExpr& value,
                                            const ffi::reflection::AccessPath& path) {
  // Recognize factor * var + offset, allowing either operand order for Add and Mul.
  PrimExpr var = arg;
  PrimExpr factor = IntImm(arg.ty(), 1);
  PrimExpr offset = IntImm(arg.ty(), 0);

  // Remove the constant offset, if present.
  if (const auto* add = var.as<AddObj>()) {
    if (add->b.as<IntImmObj>()) {
      var = add->a;
      offset = add->b;
    } else if (add->a.as<IntImmObj>()) {
      var = add->b;
      offset = add->a;
    } else {
      return false;
    }
  } else if (const auto* sub = var.as<SubObj>()) {
    if (!sub->b.as<IntImmObj>()) return false;
    var = sub->a;
    offset = -sub->b;
  }

  // Remove the constant factor; the remainder must be a variable.
  if (const auto* mul = var.as<MulObj>()) {
    if (mul->b.as<IntImmObj>()) {
      var = mul->a;
      factor = mul->b;
    } else if (mul->a.as<IntImmObj>()) {
      var = mul->b;
      factor = mul->a;
    } else {
      return false;
    }
  }
  if (!var.as<VarObj>() || arg.same_as(var) || IsZero(factor) ||
      var_defs_.count(var.as<VarObj>())) {
    return false;
  }

  // Check divisibility before binding the inferred variable to the quotient.
  PrimExpr delta = value - offset;
  std::string shape_path = RenderAccessPath(path);
  std::string decoded_expr = shape_path;
  if (!IsZero(offset)) {
    std::ostringstream os;
    os << "(" << shape_path << " - " << offset.as_or_throw<IntImm>()->value << ")";
    decoded_expr = os.str();
  }
  if (!IsOne(factor)) {
    std::ostringstream os;
    os << factor.as_or_throw<IntImm>()->value;
    std::string factor_text = os.str();
    EmitAssert(truncmod(delta, factor) == 0, "ValueError", "Invalid ", shape_path, " on argument #",
               std::to_string(GetParamIndex(path)), when_calling_imm_, sig_imm_, "`,\n  expected ",
               decoded_expr, " to be divisible by ", factor_text);
    decoded_expr += " // " + factor_text;
  }
  BindScalar(var, truncdiv(delta, factor), path, true);
  shape_var_exprs_.emplace(var.as<VarObj>(), std::move(decoded_expr));
  return true;
}

bool TVMFFIABIBuilder::BindPointer(const Var& arg, const Expr& value,
                                   const ffi::reflection::AccessPath& path, bool with_lets) {
  TVM_FFI_ICHECK(ffi::StructuralEqual()(arg->ty, value->ty));
  auto it = var_defs_.find(arg.get());
  if (it == var_defs_.end()) {
    var_defs_.emplace(arg.get(), VarDefInfo{value, path});
    if (with_lets) {
      init_nest_.emplace_back(Bind(arg, value));
    }
    return true;
  }

  auto pointer_as_uint = [](const Expr& expr) {
    return Call(PrimType::UInt(64), tirx::reinterpret_op(), {expr}).as_or_throw<PrimExpr>();
  };
  PrimExpr prev_value = pointer_as_uint(it->second.value);
  PrimExpr current_value = pointer_as_uint(value);
  PrimExpr condition = analyzer_->Simplify(prev_value == current_value);
  if (IsZero(condition)) {
    TVM_FFI_THROW(InternalError) << "Bind has an unmet pointer assertion at "
                                 << RenderAccessPath(path);
  }
  if (!IsOne(condition)) {
    ffi::String current_path = RenderAccessPath(path);
    ffi::String first_path = RenderAccessPath(it->second.first_def_path);
    ffi::Array<StringImm> parts{StringImm("Mismatched "), StringImm(current_path)};
    if (!first_path.empty() && first_path != current_path) {
      parts.push_back(StringImm("`,\n  expected to match "));
      parts.push_back(StringImm(first_path));
    }
    asserts_.emplace_back(AssertStmt(condition, StringImm("ValueError"), parts));
  }
  return false;
}

// ============================================================
// ExprPathRenderer (generic expr-to-string via ExprFunctor)
// ============================================================

/*!
 * \brief Render PrimExpr to string with variable names replaced by ffi::reflection::AccessPath
 * names.
 *
 * Uses ExprFunctor for generic dispatch over all expression types.
 * The default TIR printer sanitizes Var names (e.g. "B.shape[0]" -> "B_shape_0_")
 * and adds type annotations (e.g. T.int64(1)). This functor preserves original path
 * names and uses plain integer formatting for human-readable error messages.
 */
class ExprPathRenderer : public ExprFunctor<std::string(const Expr&)> {
 public:
  using FVarName = std::function<std::string(const VarObj*)>;
  explicit ExprPathRenderer(FVarName f_var_name) : f_var_name_(std::move(f_var_name)) {}

 protected:
  std::string Dispatch_(const VarObj* op) final { return f_var_name_(op); }
  std::string Dispatch_(const IntImmObj* op) final {
    std::ostringstream os;
    os << op->value;
    return os.str();
  }
  std::string Dispatch_(const FloatImmObj* op) final {
    std::ostringstream os;
    os << op->value;
    return os.str();
  }
  std::string Dispatch_(const prim::CastObj* op) final { return Dispatch(op->value); }
  std::string Dispatch_(const prim::AddObj* op) final { return BinOp(op->a, " + ", op->b); }
  std::string Dispatch_(const prim::SubObj* op) final { return BinOp(op->a, " - ", op->b); }
  std::string Dispatch_(const prim::MulObj* op) final { return BinOp(op->a, " * ", op->b); }
  std::string Dispatch_(const prim::DivObj* op) final { return BinOp(op->a, " / ", op->b); }
  std::string Dispatch_(const prim::ModObj* op) final { return BinOp(op->a, " % ", op->b); }
  std::string Dispatch_(const prim::FloorDivObj* op) final {
    return FuncOp("floordiv", op->a, op->b);
  }
  std::string Dispatch_(const prim::FloorModObj* op) final {
    return FuncOp("floormod", op->a, op->b);
  }
  std::string Dispatch_(const prim::MinObj* op) final { return FuncOp("min", op->a, op->b); }
  std::string Dispatch_(const prim::MaxObj* op) final { return FuncOp("max", op->a, op->b); }
  // Fallback: use operator<< for unhandled expression types.
  std::string DispatchDefault_(const ffi::Object* op) final {
    std::ostringstream os;
    os << ffi::GetRef<Expr>(static_cast<const ExprObj*>(op));
    return os.str();
  }

 private:
  std::string BinOp(const PrimExpr& a, const char* op, const PrimExpr& b) {
    return Dispatch(a) + op + Dispatch(b);
  }
  std::string FuncOp(const char* name, const PrimExpr& a, const PrimExpr& b) {
    return std::string(name) + "(" + Dispatch(a) + ", " + Dispatch(b) + ")";
  }
  FVarName f_var_name_;
};

// ============================================================
// RenderPendingAsserts
// ============================================================

void TVMFFIABIBuilder::RenderPendingAsserts() {
  if (pending_const_asserts_.empty()) return;

  ExprPathRenderer renderer([this](const VarObj* v) -> std::string {
    if (auto inferred = shape_var_exprs_.find(v); inferred != shape_var_exprs_.end()) {
      return "(" + inferred->second + ")";
    }
    auto it = var_defs_.find(v);
    if (it != var_defs_.end()) {
      ffi::String path = RenderAccessPath(it->second.first_def_path);
      if (!path.empty()) return std::string(path);
    }
    return std::string(v->name);
  });

  for (auto& pending : pending_const_asserts_) {
    std::string display_str = renderer.Dispatch(pending.expected_expr);

    ffi::String path_str = RenderAccessPath(pending.path);
    int param_index = GetParamIndex(pending.path);
    ffi::Array<StringImm> parts;
    parts.push_back(StringImm("Invalid "));
    parts.push_back(StringImm(path_str));
    if (param_index >= 0) {
      parts.push_back(StringImm(" on argument #"));
      parts.push_back(StringImm(std::to_string(param_index)));
    }
    parts.push_back(when_calling_imm_);
    parts.push_back(sig_imm_);
    parts.push_back(StringImm("`,\n  expected "));
    parts.push_back(StringImm(display_str));
    asserts_.emplace_back(AssertStmt(pending.condition, StringImm("ValueError"), parts));
  }
  pending_const_asserts_.clear();
}

// ============================================================
// Finalize
// ============================================================

TVMFFIABIBuilder::Result TVMFFIABIBuilder::Finalize() {
  RenderPendingAsserts();
  if (required_checks_) {
    // Only the binder's statements are mandatory. The user body is appended later.
    auto require = [](const AssertStmt& check) -> ffi::UnchangedOr<ffi::Any> {
      std::string message;
      for (const auto& part : check->message_parts) message += part->value;
      return ffi::Any(Require(check->condition, check->error_kind, StringImm(message)));
    };
    for (auto* stmts : {&init_nest_, &asserts_}) {
      for (auto& stmt : *stmts) {
        stmt = ffi::StructuralMap<ffi::WalkOrder::kPostOrder>(std::move(stmt), require)
                   .as_or_throw<Stmt>();
      }
    }
  }
  Result result;
  result.var_defs = std::move(var_defs_);
  result.init_nest = std::move(init_nest_);
  result.asserts = std::move(asserts_);
  result.decl_tensors = std::move(decl_tensors_);
  return result;
}

// ============================================================
// Per-dtype type-check + value-load methods
// ============================================================

/*! \brief Load the i-th packed argument as the given type. */
Expr TVMFFIABIBuilder::LoadTVMFFIAnyUnionValue(const Var& v_packed_args, int param_index,
                                               Type arg_type) {
  ffi::Array<Expr> call_args{v_packed_args, IntImm::Int32(param_index),
                             IntImm::Int32(tirx::kTVMFFIAnyUnionValue)};
  if (auto prim_type = arg_type.as<PrimType>()) {
    PrimType api_type = APIType(prim_type.value());
    PrimExpr res = Call(api_type, tirx::abi_field_get_op(), call_args).as_or_throw<PrimExpr>();
    if (api_type != prim_type.value()) {
      res = prim::Cast(prim_type.value(), res);
    }
    return res;
  }
  TVM_FFI_CHECK(arg_type.as<PtrTypeObj>(), TypeError)
      << "Packed union values must have primitive or pointer type, but got " << arg_type;
  return Call(std::move(arg_type), tirx::abi_field_get_op(), call_args);
}

Expr TVMFFIABIBuilder::DecodeParamOpaqueHandle(int param_index, const PrimExpr& type_index,
                                               bool require_tensor) {
  auto is_tensor = type_index == ffi::TypeIndex::kTVMFFITensor;
  auto is_dltensor = type_index == ffi::TypeIndex::kTVMFFIDLTensorPtr;
  if (require_tensor) {
    EmitTypeIndexCheck(param_index, is_dltensor || is_tensor, "Tensor");
  } else {
    std::string expected = params_[param_index]->ty.as<TensorTypeObj>() ? "Tensor" : "pointer";
    EmitTypeIndexCheck(param_index,
                       type_index == ffi::TypeIndex::kTVMFFINone ||
                           type_index == ffi::TypeIndex::kTVMFFIOpaquePtr || is_dltensor ||
                           type_index >= ffi::TypeIndex::kTVMFFIStaticObjectBegin,
                       expected);
  }
  Expr arg_value = LoadTVMFFIAnyUnionValue(v_packed_args_, param_index, PtrType::VoidPtrType());
  if (require_tensor) {
    // Validate the object before adding the offset to its embedded descriptor.
    EmitTypeIndexCheck(param_index,
                       !Call(PrimType::Bool(), isnullptr_op(), {arg_value}).as_or_throw<PrimExpr>(),
                       "non-null Tensor");
  }
  const int64_t object_cell_offset = sizeof(TVMFFIObject);
  static_assert(sizeof(TVMFFIObject) == 24);
  Expr handle_from_tensor = Call(PtrType::VoidPtrType(), tirx::handle_add_byte_offset_op(),
                                 {arg_value, IntImm::Int32(object_cell_offset)});
  return Call(PtrType::VoidPtrType(), prim::if_then_else_op(),
              {is_tensor, handle_from_tensor, arg_value});
}

PrimExpr TVMFFIABIBuilder::DecodeParamBool(int param_index, const PrimExpr& type_index) {
  // ── Type check: accept bool or int ─────────────────────────
  EmitTypeIndexCheck(
      param_index,
      type_index == ffi::TypeIndex::kTVMFFIBool || type_index == ffi::TypeIndex::kTVMFFIInt,
      "boolean");
  return prim::Cast(PrimType::Bool(),
                    LoadTVMFFIAnyUnionValue(v_packed_args_, param_index, PrimType::Int(64)));
}

PrimExpr TVMFFIABIBuilder::DecodeParamInt(int param_index, const PrimExpr& type_index,
                                          PrimType dtype) {
  // ── Type check: accept int or bool ─────────────────────────
  EmitTypeIndexCheck(
      param_index,
      type_index == ffi::TypeIndex::kTVMFFIInt || type_index == ffi::TypeIndex::kTVMFFIBool, "int");
  return LoadTVMFFIAnyUnionValue(v_packed_args_, param_index, dtype);
}

PrimExpr TVMFFIABIBuilder::DecodeParamFloat(int param_index, const PrimExpr& type_index,
                                            PrimType dtype) {
  // ── Type check: accept float, int, or bool ─────────────────
  EmitTypeIndexCheck(param_index,
                     type_index == ffi::TypeIndex::kTVMFFIFloat ||
                         type_index == ffi::TypeIndex::kTVMFFIInt ||
                         type_index == ffi::TypeIndex::kTVMFFIBool,
                     "float");
  return prim::Select(
      type_index == ffi::TypeIndex::kTVMFFIFloat,
      /* true_value = */ LoadTVMFFIAnyUnionValue(v_packed_args_, param_index, dtype),
      /* false_value = */
      prim::Cast(dtype, LoadTVMFFIAnyUnionValue(v_packed_args_, param_index, PrimType::Int(64))));
}

// ============================================================
// DecodeParam (primary public method)
// ============================================================

void TVMFFIABIBuilder::DecodeParam(int param_index, bool tensor_view, bool dispatch_key) {
  Var param = params_[param_index];

  // Extract type_index from packed_args
  Var type_index(param->name + ".type_index", PrimType::Int(32));
  init_nest_.push_back(Bind(type_index, Call(PrimType::Int(32), tirx::abi_field_get_op(),
                                             {v_packed_args_, IntImm::Int32(param_index),
                                              IntImm::Int32(tirx::kTVMFFIAnyTypeIndex)})
                                            .as_or_throw<PrimExpr>()));

  ffi::reflection::AccessPath param_path =
      ffi::reflection::AccessPath::Root()->Extend(AccessStep::ArrayItem(param_index));

  if (tensor_view) {
    TVM_FFI_CHECK(param->ty.as<PtrTypeObj>(), TypeError) << "Expected a TensorView handle";
    BindPointer(param,
                DecodeParamOpaqueHandle(param_index, type_index.as_or_throw<PrimExpr>(), true),
                param_path, true);
    BindDevice(param, param_index, param->name, param_path);
    auto ndim = Call(PrimType::Int(32), abi_field_get_op(),
                     {param, IntImm::Int32(0), IntImm::Int32(kDLTensorNDim)})
                    .as_or_throw<PrimExpr>();
    EmitAssert(ndim >= 0, "ValueError", "Invalid TensorView rank");
    auto shape = Call(PtrType::VoidPtrType(), abi_field_get_op(),
                      {param, IntImm::Int32(0), IntImm::Int32(kDLTensorShape)});
    EmitAssert(
        ndim == 0 || !Call(PrimType::Bool(), isnullptr_op(), {shape}).as_or_throw<PrimExpr>(),
        "ValueError", "Missing TensorView shape");
    return;
  }

  if (param->ty.as<AnyTypeObj>()) {
    init_nest_.push_back(Bind(
        param, Call(param->ty, abi_field_get_op(),
                    {v_packed_args_, IntImm::Int32(param_index), IntImm::Int32(kTVMFFIAnyValue)})));
    var_defs_.emplace(param.get(), VarDefInfo{param, param_path});
    return;
  } else if (param->ty.as<ObjectTypeObj>()) {
    // Generic ffi.Object accepts every concrete object tag, but never null.
    // Keep this check active even when optional assertions are disabled.
    init_nest_.push_back(If(
        type_index.as_or_throw<PrimExpr>() < IntImm::Int32(kTVMFFIStaticObjectBegin),
        SeqStmt({Evaluate(Call(PrimType::Void(), call_extern_op(),
                               {StringImm("TVMFFIErrorSetRaisedFromCStr"), StringImm("TypeError"),
                                StringImm("Expected non-null ffi.Object")})),
                 Evaluate(Call(PrimType::Void(), throw_last_error_op(), {}))})));
    Expr value =
        Call(param->ty, abi_field_get_op(),
             {v_packed_args_, IntImm::Int32(param_index), IntImm::Int32(kTVMFFIAnyUnionValue)});
    init_nest_.push_back(Bind(param, value));
    var_defs_.emplace(param.get(), VarDefInfo{param, param_path});
    return;
  }

  if (param->ty.as<NoneTypeObj>()) {
    // A None parameter still occupies an ABI slot, even when the body ignores it.
    EmitTypeIndexCheck(param_index,
                       type_index.as_or_throw<PrimExpr>() == ffi::TypeIndex::kTVMFFINone, "None");
    return;
  }

  if (param->ty.as<TensorTypeObj>()) {
    Var handle(param->name + ".handle", PtrType::VoidPtrType());
    Expr handle_value =
        DecodeParamOpaqueHandle(param_index, type_index.as_or_throw<PrimExpr>(), required_checks_);
    BindPointer(handle, handle_value, param_path, true);
    tensor_handles_.emplace(param.get(), handle);
    return;
  }

  if (param->ty.as<PtrTypeObj>()) {
    Expr handle_value = DecodeParamOpaqueHandle(param_index, type_index.as_or_throw<PrimExpr>());
    Expr pointer_value = Call(param->ty, tirx::reinterpret_op(), {handle_value});
    BindPointer(param, pointer_value, param_path, true);
    return;
  }

  PrimType dtype = param->ty.as_or_throw<PrimType>();

  // Type-check and load value via per-dtype dispatch
  PrimExpr arg_value{ffi::UnsafeInit{}};
  if (dtype.MatchesCode(DLDataTypeCode::kDLBool)) {
    arg_value = DecodeParamBool(param_index, type_index.as_or_throw<PrimExpr>());
  } else if (dtype.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt)) {
    arg_value = DecodeParamInt(param_index, type_index.as_or_throw<PrimExpr>(), dtype);
  } else {
    TVM_FFI_ICHECK(dtype.MatchesCode(DLDataTypeCode::kDLFloat, DLDataTypeCode::kDLBfloat));
    arg_value = DecodeParamFloat(param_index, type_index.as_or_throw<PrimExpr>(), dtype);
  }

  if (dispatch_key && dtype.bits() < 64) {
    auto raw = LoadTVMFFIAnyUnionValue(v_packed_args_, param_index, PrimType::Int(64));
    EmitAssert(cast(arg_value, raw.ty()) == raw, "ValueError",
               "Dispatch key out of range: ", param->name);
  }

  // Bind scalar param to loaded value (defines vars before tensor binds reference them)
  BindScalar(param.as_or_throw<PrimExpr>(), arg_value, param_path, true);
}

// ============================================================
// DecodeAllParams (primary public method)
// ============================================================

void TVMFFIABIBuilder::DecodeAllParams(const ffi::Array<int64_t>& tensor_views,
                                       const ffi::Array<int64_t>& dispatch_keys) {
  required_checks_ = !tensor_views.empty() || !dispatch_keys.empty();
  auto positions = [&](const ffi::Array<int64_t>& indices) {
    std::vector<bool> flags(indices.empty() ? 0 : params_.size());
    for (int64_t i : indices) {
      TVM_FFI_CHECK(i >= 0 && static_cast<size_t>(i) < params_.size(), ValueError)
          << "Invalid parameter position " << i;
      flags[i] = true;
    }
    return flags;
  };
  auto views = positions(tensor_views);
  auto keys = positions(dispatch_keys);
  for (size_t i = 0; i < params_.size(); ++i) {
    DecodeParam(i, !views.empty() && views[i], !keys.empty() && keys[i]);
  }
  BindTensors();
}

// Multiplying int32 extents can wrap to zero for a nonempty tensor.
static PrimExpr IsEmptyTensor(const TensorVar& tensor) {
  PrimExpr empty = IntImm::Bool(false);
  for (const auto& extent : tensor.shape()) empty = empty || extent == 0;
  return empty;
}

void TVMFFIABIBuilder::BindTensors() {
  int num_args = static_cast<int>(params_.size());

  // Shape pass 1: Prefer bare-variable dimensions across all arguments.
  // Per-tensor safety checks still precede the corresponding field loads.
  for (int i = 0; i < num_args; ++i) {
    Var param = params_[i];
    if (auto tensor = param.as<TensorVar>()) {
      Var handle = tensor_handles_.at(param.get());
      ffi::reflection::AccessPath param_path = ffi::reflection::AccessPath::Root()
                                                   ->Extend(AccessStep::ArrayItem(i))
                                                   ->Attr(ffi::String(tensor.value()->name));
      Expr data =
          DecodeParamDLTensor(tensor.value(), handle, func_name_ + "." + param->name, param_path);
      decl_tensors_.push_back(Bind(tensor.value(), Call(tensor.value().ty(), tirx::decl_tensor_op(),
                                                        {data}, {}, {tensor.value().ty()})));
      Stmt alignment =
          Evaluate(Call(PrimType::Void(), tirx::assume_aligned_op(),
                        {tensor.value(), IntImm::Int32(tensor.value().ty()->data_alignment)}));
      // Empty tensors and opaque device handles carry no data-address alignment promise.
      // DecodeParamDLTensor has already checked or bound the expected device type.
      PrimExpr device_type = device_type_;
      PrimExpr direct_address = device_type <= IntImm::Int32(kDLCUDAHost) ||
                                device_type == IntImm::Int32(kDLCUDAManaged) ||
                                device_type == IntImm::Int32(kDLROCM) ||
                                device_type == IntImm::Int32(kDLROCMHost);
      PrimExpr aligned_storage =
          analyzer_->Simplify(!IsEmptyTensor(tensor.value()) && direct_address);
      if (IsOne(aligned_storage)) {
        decl_tensors_.push_back(alignment);
      } else if (!IsZero(aligned_storage)) {
        decl_tensors_.push_back(If(aligned_storage, alignment));
      }
    }
  }
  // Integer-expression pass 2: Infer only variables not defined by a bare dimension.
  for (auto& shape : pending_int_exprs_) {
    shape.needs_check = !TryBindLinearIntExpr(shape.arg, shape.value, shape.path);
  }
  // Integer-expression pass 3: Check the remaining expressions after all bindings are known.
  for (const auto& shape : pending_int_exprs_) {
    if (shape.needs_check) {
      BindScalar(shape.arg, shape.value, shape.path, true);
    }
  }
  pending_int_exprs_.clear();
}

// ============================================================
// DLTensorGetFieldPtr (helper for shape/strides pointer extraction)
// ============================================================

Var TVMFFIABIBuilder::DLTensorGetFieldPtr(const Var& handle, int field_kind,
                                          const std::string& var_name) {
  Type pointer_type = PtrType(DefaultIndexType());
  Var ptr(var_name, pointer_type);
  init_nest_.emplace_back(Bind(ptr, Call(pointer_type, tirx::abi_field_get_op(),
                                         {handle, IntImm::Int32(0), IntImm::Int32(field_kind)})));
  return ptr;
}

// ============================================================
// LoadInt64ArrayElem (helper for shape/strides element access)
// ============================================================

PrimExpr TVMFFIABIBuilder::LoadInt64ArrayElem(const Var& ptr, int index) {
  return Call(DefaultIndexType(), tirx::abi_field_get_op(),
              {ptr, IntImm::Int32(index), IntImm::Int32(tirx::kInt64ArrayElem)})
      .as_or_throw<PrimExpr>();
}

// ============================================================
// Strides validation subfunctions
// ============================================================

void TVMFFIABIBuilder::BindCompactStrides(const TensorVar& tensor, const Var& strides_ptr,
                                          const PrimExpr& v_strides_is_null,
                                          const ffi::reflection::AccessPath& param_path) {
  PrimType stype = DefaultIndexType();
  PrimExpr expect_stride = IntImm(stype, 1);
  ffi::Array<PrimExpr> conds;
  for (size_t i = tensor.shape().size(); i != 0; --i) {
    size_t k = i - 1;
    PrimExpr svalue = LoadInt64ArrayElem(strides_ptr, static_cast<int>(k));
    conds.push_back(tensor.shape()[k] == 1 || expect_stride == svalue);
    expect_stride = expect_stride * cast(tensor.shape()[k], stype);
  }
  if (conds.size() != 0) {
    int param_index = GetParamIndex(param_path);
    Stmt check = AssertStmt(
        foldl([](PrimExpr a, PrimExpr b, Location loc) { return logical_and(a, b, loc); },
              IntImm::Bool(true), conds),
        StringImm("ValueError"),
        ffi::Array<StringImm>({StringImm("Mismatched "), StringImm(tensor->name),
                               StringImm(".strides on argument #"),
                               StringImm(std::to_string(param_index)), when_calling_imm_, sig_imm_,
                               StringImm("`,\n  expected to be compact array")}));
    check = If(prim::Not(v_strides_is_null), check);
    asserts_.emplace_back(SeqStmt({check}));
  }
}

void TVMFFIABIBuilder::BindRegularStrides(const TensorVar& tensor, const Var& strides_ptr,
                                          const Var& shape_ptr, const PrimExpr& v_strides_is_null,
                                          const ffi::reflection::AccessPath& param_path) {
  PrimExpr stride_from_shape = IntImm::Int64(1);
  auto strides = MatchShapeStridePattern(tensor.ty()).value().get<1>();
  for (int k = static_cast<int>(strides.size() - 1); k >= 0; k--) {
    PrimType stride_type = strides[k].ty();
    PrimExpr stride =
        tvm::if_then_else(v_strides_is_null, stride_from_shape, LoadInt64ArrayElem(strides_ptr, k));
    PrimExpr value = cast(stride, stride_type);
    if (stride_type.bits() < 64) {
      EmitAssert(cast(value, stride.ty()) == stride, "ValueError", "Invalid stride in ",
                 tensor->name);
    }
    BindScalar(strides[k], value, param_path->Attr(ffi::String("strides"))->ArrayItem(k), true);
    stride_from_shape *= LoadInt64ArrayElem(shape_ptr, k);
  }
}

// ============================================================
// DecodeParamDLTensor (private)
// ============================================================

Expr TVMFFIABIBuilder::DecodeParamDLTensor(const TensorVar& tensor, const Var& handle,
                                           const std::string& arg_name,
                                           ffi::reflection::AccessPath base_path) {
  auto pattern = MatchShapeStridePattern(tensor.ty());
  TVM_FFI_CHECK(pattern.has_value(), ValueError)
      << "Tensor parameters require a shape-aligned strided memory layout";
  PrimExpr elem_offset = pattern.value().get<2>();
  const PrimType tvm_ndim_type = PrimType::Int(32);

  std::string buf_name = tensor->name;
  ffi::reflection::AccessPath param_path = base_path;
  int param_index = GetParamIndex(base_path);

  // ── Section: Null pointer check ──────────────────────────────
  if (v_packed_args_.defined() && !required_checks_) {
    EmitTypeIndexCheck(
        param_index,
        !Call(PrimType::Bool(), tirx::isnullptr_op(), {handle}).as_or_throw<PrimExpr>(), "Tensor");
  }

  // ── Section: ndim ────────────────────────────────────────────
  PrimExpr v_ndim = Call(tvm_ndim_type, tirx::abi_field_get_op(),
                         {handle, IntImm::Int32(0), IntImm::Int32(tirx::kDLTensorNDim)})
                        .as_or_throw<PrimExpr>();
  PrimExpr a_ndim = IntImm(tvm_ndim_type, static_cast<int64_t>(tensor.shape().size()));
  EmitAssert(a_ndim == v_ndim, "ValueError",  //
             "Mismatched ", buf_name, ".ndim on argument #", std::to_string(param_index),
             when_calling_imm_, sig_imm_, "`,\n  expected ", std::to_string(tensor.shape().size()));

  // ── Section: dtype ───────────────────────────────────────────
  {
    PrimExpr code_matches =
        Call(PrimType::UInt(8), tirx::abi_field_get_op(),
             {handle, IntImm::Int32(0), IntImm::Int32(tirx::kDLTensorTypeCode)})
            .as_or_throw<PrimExpr>() == IntImm(PrimType::UInt(8), tensor.dtype().code());
    PrimExpr bits_matches =
        Call(PrimType::UInt(8), tirx::abi_field_get_op(),
             {handle, IntImm::Int32(0), IntImm::Int32(tirx::kDLTensorTypeBits)})
            .as_or_throw<PrimExpr>() == IntImm(PrimType::UInt(8), tensor.dtype().bits());
    PrimExpr lanes_matches =
        Call(PrimType::UInt(16), tirx::abi_field_get_op(),
             {handle, IntImm::Int32(0), IntImm::Int32(tirx::kDLTensorTypeLanes)})
            .as_or_throw<PrimExpr>() == IntImm(PrimType::UInt(16), tensor.dtype().lanes());
    PrimExpr cond = code_matches && bits_matches && lanes_matches;
    if (!(tensor.dtype() == PrimType::Int(1) || tensor.dtype() == PrimType::Int(4) ||
          tensor.dtype() == PrimType::UInt(4))) {
      std::ostringstream dtype_os;
      dtype_os << tensor.dtype()->dtype;
      EmitAssert(cond, "TypeError",  //
                 "Mismatched ", buf_name, ".dtype on argument #", std::to_string(param_index),
                 when_calling_imm_, sig_imm_, "`,\n  expected ", dtype_os.str());
    }
  }

  // ── Section: shape ───────────────────────────────────────────
  Var shape_ptr = DLTensorGetFieldPtr(handle, tirx::kDLTensorShape, arg_name + "_shape");
  if (v_packed_args_.defined() && required_checks_ && !tensor.shape().empty()) {
    EmitAssert(!Call(PrimType::Bool(), isnullptr_op(), {shape_ptr}).as_or_throw<PrimExpr>(),
               "ValueError", "Missing tensor shape in ", buf_name);
  }
  for (size_t k = 0; k < tensor.shape().size(); ++k) {
    if (tensor.dtype() == PrimType::Int(4) || tensor.dtype() == PrimType::UInt(4) ||
        tensor.dtype() == PrimType::Int(1)) {
      break;
    }
    ffi::reflection::AccessPath shape_k_path = param_path->Attr(ffi::String("shape"))->ArrayItem(k);
    PrimExpr shape = tensor.shape()[k];
    PrimExpr extent = LoadInt64ArrayElem(shape_ptr, static_cast<int>(k));
    PrimExpr value = cast(extent, shape.ty());
    if (required_checks_) {
      EmitAssert(extent >= 0 && cast(value, extent.ty()) == extent, "ValueError",
                 "Invalid extent in ", buf_name, ".shape");
    }
    if (shape.as<VarObj>()) {
      BindScalar(shape, value, shape_k_path, true);
    } else {
      pending_int_exprs_.push_back({shape, value, shape_k_path});
    }
  }

  // ── Section: strides ─────────────────────────────────────────
  Var strides_ptr = DLTensorGetFieldPtr(handle, tirx::kDLTensorStrides, arg_name + "_strides");
  PrimExpr v_strides_is_null =
      Call(PrimType::Bool(), tirx::isnullptr_op(), {strides_ptr}).as_or_throw<PrimExpr>();
  if (!tensor.ty()->layout.has_value()) {
    BindCompactStrides(tensor, strides_ptr, v_strides_is_null, param_path);
  } else {
    BindRegularStrides(tensor, strides_ptr, shape_ptr, v_strides_is_null, param_path);
  }

  // ── Section: byte_offset ─────────────────────────────────────
  int data_bytes = static_cast<int>(tensor.dtype().StorageBytes());
  ffi::reflection::AccessPath byte_offset_path = param_path->Attr(ffi::String("byte_offset"));
  if (const auto* const_offset = elem_offset.as<IntImmObj>()) {
    BindScalar(IntImm(PrimType::UInt(64), const_offset->value * data_bytes),
               Call(PrimType::UInt(64), tirx::abi_field_get_op(),
                    {handle, IntImm::Int32(0), IntImm::Int32(tirx::kDLTensorByteOffset)})
                   .as_or_throw<PrimExpr>(),
               byte_offset_path, true);
  } else {
    PrimExpr byte_offset =
        Call(PrimType::UInt(64), tirx::abi_field_get_op(),
             {handle, IntImm::Int32(0), IntImm::Int32(tirx::kDLTensorByteOffset)})
            .as_or_throw<PrimExpr>();
    EmitAssert(truncmod(byte_offset, MakeConst(PrimType::UInt(64), data_bytes)) ==
                   MakeConst(PrimType::UInt(64), 0),
               "ValueError", "Tensor byte offset must be divisible by its element size");
    PrimExpr origin = byte_offset / MakeConst(PrimType::UInt(64), data_bytes);
    PrimExpr runtime_origin = cast(origin, elem_offset.ty());
    if (elem_offset.ty().bits() < 64) {
      EmitAssert(runtime_origin >= 0 && cast(runtime_origin, origin.ty()) == origin, "ValueError",
                 "Invalid element offset in ", buf_name);
    }
    if (elem_offset.as<VarObj>()) {
      BindScalar(elem_offset, runtime_origin, byte_offset_path, true);
    } else {
      // Linear offsets bind in element units, after byte-offset conversion.
      pending_int_exprs_.push_back(
          {elem_offset, runtime_origin, param_path->Attr(ffi::String("elem_offset"))});
    }
  }

  // TensorView arguments have already been checked together by the packed entry.
  if (v_packed_args_.defined()) BindDevice(handle, param_index, buf_name, param_path);

  // ── Section: data pointer ────────────────────────────────────
  {
    ffi::reflection::AccessPath data_path = param_path->Attr(ffi::String("data"));
    Expr raw_data = Call(PtrType::VoidPtrType(), tirx::abi_field_get_op(),
                         {handle, IntImm::Int32(0), IntImm::Int32(tirx::kDLTensorData)});
    Expr typed_data = Call(tensor.ty()->DataPtrType(), tirx::reinterpret_op(), {raw_data});
    {
      Expr vptr = typed_data;

      // Shape variables can be defined by a later parameter.
      PrimExpr empty_alloc = IsEmptyTensor(tensor);
      PrimExpr data_non_null =
          !Call(PrimType::Bool(), tirx::isnullptr_op(), {vptr}).as_or_throw<PrimExpr>();
      asserts_.emplace_back(AssertStmt(
          empty_alloc || data_non_null, StringImm("ValueError"),
          ffi::Array<StringImm>({StringImm(buf_name),
                                 StringImm(" data pointer is NULL on argument #"),
                                 StringImm(std::to_string(param_index)), when_calling_imm_,
                                 sig_imm_, StringImm("`,\n  expected non-NULL data pointer")})));

      {
        // Only direct-address devices expose the data address in DLTensor::data.
        // Opaque device handles (such as OpenCL buffer descriptors) have no such alignment.
        // Reuse the checked device type so fixed-target guards simplify statically.
        PrimExpr device_type = device_type_;
        PrimExpr direct_address = device_type <= IntImm::Int32(kDLCUDAHost) ||
                                  device_type == IntImm::Int32(kDLCUDAManaged) ||
                                  device_type == IntImm::Int32(kDLROCM) ||
                                  device_type == IntImm::Int32(kDLROCMHost);
        // Keep this predicate consistent with ffi::IsDirectAddressDevice.
        // Check the allocation base, matching the assume_aligned on tensor data.
        if (tensor.ty()->data_alignment > 1) {
          Expr handle =
              Call(PtrType::VoidPtrType(), tirx::reinterpret_op(), ffi::Array<Expr>{vptr});
          PrimExpr ptr_as_int =
              Call(PrimType::UInt(64), tirx::reinterpret_op(), ffi::Array<Expr>{handle})
                  .as_or_throw<PrimExpr>();
          PrimExpr align_cond =
              truncmod(ptr_as_int, IntImm(PrimType::UInt(64), tensor.ty()->data_alignment)) ==
              IntImm(PrimType::UInt(64), 0);
          asserts_.emplace_back(AssertStmt(
              empty_alloc || !direct_address || align_cond, StringImm("ValueError"),
              ffi::Array<StringImm>({StringImm("Misaligned Tensor data on argument #"),
                                     StringImm(std::to_string(param_index)), when_calling_imm_,
                                     sig_imm_, StringImm("`,\n  expected data alignment="),
                                     StringImm(std::to_string(tensor.ty()->data_alignment)),
                                     StringImm(" bytes")})));
        }
      }
    }
    return typed_data;
  }
}

void TVMFFIABIBuilder::BindDevice(const Var& handle, int param_index, const std::string& buf_name,
                                  const ffi::reflection::AccessPath& param_path) {
  PrimExpr actual_device_type =
      Call(PrimType::Int(32), tirx::abi_field_get_op(),
           {handle, IntImm::Int32(0), IntImm::Int32(tirx::kDLTensorDeviceType)})
          .as_or_throw<PrimExpr>();
  // Use custom assertion for device_type to show human-readable device name
  if (const auto* const_dt = device_type_.as<IntImmObj>()) {
    PrimExpr cond = analyzer_->Simplify(IntImm::Int32(const_dt->value) == actual_device_type);
    if (!IsOne(cond)) {
      std::string device_name = runtime::DLDeviceType2Str(const_dt->value.as<int>().value());
      EmitAssert(cond, "ValueError",  //
                 "Mismatched ", buf_name, ".device_type on argument #", std::to_string(param_index),
                 when_calling_imm_, sig_imm_, "`,\n  expected ", device_name);
    }
  } else {
    ffi::reflection::AccessPath device_type_path = param_path->Attr(ffi::String("device_type"));
    BindScalar(device_type_, actual_device_type, device_type_path, true);
  }
  ffi::reflection::AccessPath device_id_path = param_path->Attr(ffi::String("device_id"));
  BindScalar(device_id_,
             Call(PrimType::Int(32), tirx::abi_field_get_op(),
                  {handle, IntImm::Int32(0), IntImm::Int32(tirx::kDLTensorDeviceId)})
                 .as_or_throw<PrimExpr>(),
             device_id_path, true);
}

static Function FreshBody(Function func, size_t nargs, const ffi::Array<Expr>& captures = {}) {
  TVM_FFI_CHECK(IsVoidType(func->ret_type), TypeError) << "Dispatch requires a void specialization";
  TVM_FFI_CHECK_EQ(func->params.size(), nargs + captures.size(), TypeError)
      << "Wrong number of arguments to specialization";
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(func->body, [](const ReturnObj*) {
    TVM_FFI_THROW(ValueError) << "A dispatched body cannot return from the enclosing function";
    return ffi::WalkResult::Advance();
  });
  // A cached specialization can occur more than once, including in sibling branches.
  return captures.empty() ? RenewDef(std::move(func))
                          : BindTrailingParams(std::move(func), captures);
}

ffi::Array<Stmt> TVMFFIABIBuilder::BindInputs(ffi::String name, const ffi::Array<Var>& params,
                                              const ffi::Array<Expr>& args) {
  TVMFFIABIBuilder binder(name, params, PrimVar("device_type"), PrimVar("device_id"));
  for (size_t i = 0; i < args.size(); ++i) {
    Var param = params[i];
    if (auto tensor = param.as<TensorVar>()) {
      TVM_FFI_CHECK(args[i]->ty.as<PtrTypeObj>(), TypeError) << "Expected a TensorView";
      auto dtype = tensor.value().dtype();
      TVM_FFI_CHECK(dtype.bits() >= 8 && dtype.bits() % 8 == 0, TypeError)
          << "Dispatch requires byte-addressable elements";
      if (binder.tensor_handles_.empty()) {
        // Alignment checks still distinguish direct addresses from opaque device handles.
        auto device = Call(PrimType::Int(32), abi_field_get_op(),
                           {args[i], IntImm::Int32(0), IntImm::Int32(kDLTensorDeviceType)});
        binder.init_nest_.emplace_back(Bind(binder.device_type_.as_or_throw<Var>(), device));
      }
      binder.tensor_handles_.emplace(param.get(), args[i].as_or_throw<Var>());
    } else if (param->ty.as<PtrTypeObj>()) {
      TVM_FFI_CHECK(ffi::StructuralEqual()(param->ty, args[i]->ty), TypeError)
          << "Mismatched pointer type for " << param->name;
      binder.BindPointer(param, args[i], AccessPath::Root()->Extend(AccessStep::ArrayItem(i)),
                         true);
    } else {
      TVM_FFI_CHECK(param->ty.as<PrimTypeObj>() && ffi::StructuralEqual()(param->ty, args[i]->ty),
                    TypeError)
          << "Expected " << param->ty << " for " << param->name;
      binder.BindScalar(param.as_or_throw<PrimExpr>(), args[i].as_or_throw<PrimExpr>(),
                        AccessPath::Root()->Extend(AccessStep::ArrayItem(i)), true);
    }
  }
  binder.BindTensors();
  auto result = binder.Finalize();
  ffi::Array<Stmt> body(result.init_nest);
  for (auto stmt : result.asserts) body.push_back(stmt);
  for (auto stmt : result.decl_tensors) body.push_back(stmt);
  return body;
}

SeqStmt TVMFFIABIBuilder::BindSpecialization(Function func, const ffi::Array<Expr>& args,
                                             const ffi::Array<Expr>& captures) {
  func = FreshBody(std::move(func), args.size(), captures);
  auto name = func->GetAttr(tvm::attr::kGlobalSymbol).value_or("specialization");
  auto body = BindInputs(name, func->params, args);
  // RenewDef can leave parameter-independent statements shared with the cached body.
  body.push_back(MakeStmtUnique(func->body, /*copy_all=*/true));
  return SeqStmt(std::move(body));
}

ffi::Optional<ffi::Tuple<SeqStmt, ffi::Array<PrimExpr>, ffi::Array<SeqStmt>>>
TVMFFIABIBuilder::TryBindGroup(const ffi::Array<Function>& functions, const ffi::Array<Expr>& args,
                               const ffi::Array<ffi::Array<int64_t>>& columns) {
  // A varying extent can share a binding only if its values match a selector
  // across *every* row. Correlated but unequal dimensions need per-case checks.
  if (functions.size() < 2 || columns.empty()) return std::nullopt;
  for (const auto& func : functions) {
    if (func->params.size() != args.size()) return std::nullopt;
  }
  std::vector<ffi::Optional<PrimVar>> keys(columns.size());
  ffi::Array<Var> params;
  for (size_t i = 0; i < args.size(); ++i) {
    auto param = functions[0]->params[i];
    auto first = param.as<TensorVar>();
    if (!first) {
      for (const auto& f : functions) {
        if (!ffi::StructuralEqual()(param->ty, f->params[i]->ty)) return std::nullopt;
      }
      params.push_back(Var(param->name, param->ty));
      continue;
    }
    auto type = first.value().ty();
    auto shape = type->shape;
    for (const auto& f : functions) {
      const auto* t = f->params[i]->ty.as<TensorTypeObj>();
      if (!t || t->layout || t->scope != type->scope || t->dtype != type->dtype ||
          t->data_alignment != type->data_alignment || t->shape.size() != shape.size()) {
        return std::nullopt;
      }
    }
    for (size_t axis = 0; axis < shape.size(); ++axis) {
      std::vector<int64_t> values;
      for (const auto& f : functions) {
        auto dim = f->params[i].as_or_throw<TensorVar>().shape()[axis];
        const auto* imm = dim.as<IntImmObj>();
        if (!imm || dim.ty() != shape[axis].ty() || !imm->value.as<int64_t>()) return std::nullopt;
        values.push_back(*imm->value.as<int64_t>());
      }
      if (std::all_of(values.begin(), values.end(), [&](int64_t v) { return v == values[0]; }))
        continue;
      size_t k = 0;
      while (k < columns.size() &&
             !std::equal(values.begin(), values.end(), columns[k].begin(), columns[k].end()))
        ++k;
      if (k == columns.size()) return std::nullopt;
      if (!keys[k]) keys[k] = PrimVar("extent", shape[axis].ty());
      if (keys[k].value().ty() != shape[axis].ty()) return std::nullopt;
      shape.Set(axis, keys[k].value());
    }
    params.push_back(
        TensorVar(param->name, TensorType(shape, type->dtype, type->scope, type->data_alignment)));
  }
  ffi::Array<PrimExpr> selectors;
  for (const auto& key : keys) {
    if (!key) return std::nullopt;
    selectors.push_back(*key);
  }
  auto name = functions[0]->GetAttr(tvm::attr::kGlobalSymbol).value_or("specialization");
  auto prefix = BindInputs(name, params, args);
  ffi::Array<SeqStmt> leaves;
  for (const auto& f : functions) {
    auto fresh = FreshBody(f, args.size());
    ffi::Array<Stmt> leaf;
    // Preserve each concrete shape and its constexpr body. The shared binder
    // already proved the storage contract and the selector fixes the extents.
    for (size_t i = 0; i < params.size(); ++i) {
      Var formal = fresh->params[i];
      if (auto tensor = params[i].as<TensorVar>()) {
        leaf.push_back(
            Bind(formal, Call(formal->ty, decl_tensor_op(), {tensor->data()}, {}, {formal->ty})));
      } else {
        leaf.push_back(Bind(formal, params[i]));
      }
    }
    leaf.push_back(fresh->body);
    leaves.push_back(SeqStmt(leaf));
  }
  return ffi::Tuple(SeqStmt(prefix), selectors, leaves);
}

TVM_FFI_STATIC_INIT_BLOCK() {
  ffi::reflection::GlobalDef()
      .def("tirx.BindSpecialization", TVMFFIABIBuilder::BindSpecialization)
      .def("tirx.TryBindGroup", TVMFFIABIBuilder::TryBindGroup)
      .def("tirx.Require", [](PrimExpr cond, ffi::String kind, ffi::String message) {
        return Require(cond, StringImm(kind), StringImm(message));
      });
}

}  // namespace tirx
}  // namespace tvm
