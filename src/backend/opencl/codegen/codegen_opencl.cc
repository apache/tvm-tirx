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
 * \file codegen_opencl.cc
 */
#include "codegen_opencl.h"

#include <tvm/backend/opencl/op/memory.h>
#include <tvm/ffi/cast.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/function.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/support/gpu_thread_tag.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>

#include <cmath>
#include <string>
#include <vector>

#include "../../../codegen/build_common.h"
#include "../runtime/texture.h"
#include "opencl_fallback_module.h"

namespace tvm {
namespace codegen {

namespace {

const VarObj* TryUnwrapTextureVar(const Expr& texture) {
  if (const auto* var = texture.as<VarObj>()) {
    return var;
  }
  if (const auto* call = texture.as<CallObj>();
      call && call->op.same_as(tirx::tensor_data_ptr_op())) {
    TVM_FFI_ICHECK_EQ(call->args.size(), 1U);
    const auto* buffer = call->args[0].as<VarObj>();
    TVM_FFI_ICHECK(buffer && buffer->ty.as<TensorTypeObj>())
        << "tensor_data_ptr expects a Var with TensorType";
    return buffer;
  }
  return nullptr;
}

struct TextureArgument {
  const VarObj* var;
  const PtrTypeObj* pointer_type;
};

TextureArgument UnwrapTextureArgument(const Expr& texture) {
  const auto* var = TryUnwrapTextureVar(texture);
  TVM_FFI_ICHECK(var)
      << "Texture arguments must be a pointer Var or a tensor_data_ptr(TensorVar) projection";
  const auto* pointer_type = texture->ty.as<PtrTypeObj>();
  TVM_FFI_ICHECK(pointer_type) << "Texture arguments must have PtrType";
  TVM_FFI_ICHECK(runtime::IsTextureStorage(pointer_type->scope))
      << "Texture intrinsics only support texture buffers";
  return {var, pointer_type};
}

}  // namespace

class InferTextureAccess : public StmtExprVisitor {
 public:
  static constexpr const uint8_t kReadAccess = 1;
  static constexpr const uint8_t kWriteAccess = 2;

  InferTextureAccess() {}
  std::unordered_map<const VarObj*, std::string> Infer(const Stmt& n) {
    StmtExprVisitor::Visit(n);
    std::unordered_map<const VarObj*, std::string> storage_scope_qualifiers;
    for (auto& texture : var_access_map_) {
      if (texture.second == kReadAccess) {
        storage_scope_qualifiers.insert({texture.first, "texture_read"});
      } else if (texture.second == kWriteAccess) {
        storage_scope_qualifiers.insert({texture.first, "texture_write"});
      } else if (texture.second == (kReadAccess | kWriteAccess)) {
        storage_scope_qualifiers.insert({texture.first, ""});
      }
    }
    return storage_scope_qualifiers;
  }
  ffi::Optional<VisitInterrupt> Visit_(const BindObj* op) final {
    if (const auto* call = op->value.as<CallObj>();
        call && call->op.same_as(tirx::decl_tensor_op())) {
      if (const VarObj* source = TryUnwrapTextureVar(call->args[0])) {
        auto it = buffer_data_map_.find(source);
        buffer_data_map_[op->var.get()] = it == buffer_data_map_.end() ? source : it->second;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }
  ffi::Optional<VisitInterrupt> Visit_(const CallObj* op) final {
    if (op->op.same_as(backend::opencl::texture2d_load_op())) {
      const VarObj* texture = UnwrapTextureArgument(op->args[0]).var;
      auto it = buffer_data_map_.find(texture);
      var_access_map_[it == buffer_data_map_.end() ? texture : it->second] |= kReadAccess;
    } else if (op->op.same_as(backend::opencl::texture2d_store_op())) {
      const VarObj* texture = UnwrapTextureArgument(op->args[0]).var;
      auto it = buffer_data_map_.find(texture);
      var_access_map_[it == buffer_data_map_.end() ? texture : it->second] |= kWriteAccess;
    }
    return StmtExprVisitor::Visit_(op);
  }

 private:
  std::unordered_map<const VarObj*, uint8_t> var_access_map_;
  std::unordered_map<const VarObj*, const VarObj*> buffer_data_map_;
};

CodeGenOpenCL::CodeGenOpenCL(Target target)
    : supports_qcom_cooperative_matrix_(
          target->GetAttr<bool>("supports_qcom_cooperative_matrix").value_or(false)) {
  // Set OpenCL specific restrict keyword
  restrict_keyword_ = "restrict";
}

void CodeGenOpenCL::DeclareFunction(const GlobalVar& gvar, const Function& func) {
  if (!RegisterFunctionName(gvar, func)) return;
  if (func->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
    InitFuncState(func);
    PrintFunctionSignature(GetFunctionName(gvar), func, fwd_decl_stream);
    fwd_decl_stream << ";\n";
  }
}

void CodeGenOpenCL::AddFunction(const GlobalVar& gvar, const Function& func) {
  DeclareFunction(gvar, func);
  if (func->GetAttr(tvm::attr::kDeclaration).value_or(false)) return;
  InitFuncState(func);
  std::ostringstream parameters;
  PrintFunctionParameters(func, parameters);

  std::ostringstream previous_functions;
  stream.swap(previous_functions);
  stream << " {\n";
  PreFunctionBody(func);
  int func_scope = BeginScope();
  PrintStmt(func->body);
  EndScope(func_scope);
  PrintIndent();
  stream << "}\n\n";
  std::string body = stream.str();
  stream.swap(previous_functions);

  std::ostringstream signature;
  PrintFuncPrefix(signature);
  PrintType(func->ret_type, signature);
  PrintExtraAttrs(func, signature);
  signature << " " << GetFunctionName(gvar) << parameters.str();
  fwd_decl_stream << signature.str() << ";\n";
  stream << signature.str() << body;
}

void CodeGenOpenCL::InitFuncState(const Function& f) {
  CodeGenC::InitFuncState(f);
  texture_access_qualifiers_.clear();
  fragments_.clear();
  enable_qcom_cooperative_matrix_ = false;
  if (!f->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
    this->SetTextureScope(ffi::make_object<InferTextureAccess>()->Infer(f->body));
  }
  for (Var arg : f->params) {
    auto ptr_type = arg->ty.as<PtrTypeObj>();
    if (ptr_type && runtime::IsTextureStorage(ptr_type->scope)) {
      // Storage scope qualifiers for textures are inferred
      // and set prior to function codegen.
      continue;
    }
    if (ptr_type) {
      alloc_storage_scope_[arg.get()] = runtime::MemoryScope::Global();
    }
  }
}

void CodeGenOpenCL::PrintFuncPrefix(std::ostream& os) { os << "__kernel "; }

void CodeGenOpenCL::PrintExtraAttrs(const Function& f, std::ostream& os) {
  if (f->GetAttr(tvm::attr::kDeclaration).value_or(false)) return;
  if (enable_qcom_cooperative_matrix_) {
    os << " __attribute__((qcom_reqd_sub_group_size(\"full\")))";
  }
}

void CodeGenOpenCL::PreFunctionBody(const Function& f) {
  for (Var arg : f->params) {
    auto ptr_type = arg->ty.as<PtrTypeObj>();
    if (ptr_type && runtime::IsTextureStorage(ptr_type->scope)) {
      this->stream << "  const sampler_t image_sampler = "
                      "CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;\n";
      return;
    }
  }
}

std::string CodeGenOpenCL::Finish() {
  // inject extension enable pragma for fp16 and fp64
  if (enable_fp16_) {
    decl_stream << "#ifdef cl_khr_fp16\n"
                   "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
                   "#elif defined(cl_amd_fp16)\n"
                   "#pragma OPENCL EXTENSION cl_amd_fp16 : enable\n"
                   "#else\n"
                   "#error \"Half precision floating point not supported"
                   " by OpenCL implementation on your device.\" \n"
                   "#endif\n\n";
  }

  if (enable_fp64_) {
    decl_stream << "#ifdef cl_khr_fp64\n"
                   "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
                   "#elif defined(cl_amd_fp64)\n"
                   "#pragma OPENCL EXTENSION cl_amd_fp64 : enable\n"
                   "#else\n"
                   "#error \"Double precision floating point not supported"
                   " by OpenCL implementation on your device.\" \n"
                   "#endif\n\n";
  }

  if (enable_qcom_cooperative_matrix_) {
    decl_stream
        << "#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable\n"
           "#ifdef cl_qcom_kernel_cooperative_matrix\n"
           "#pragma OPENCL EXTENSION cl_qcom_kernel_cooperative_matrix : enable\n"
           "#endif\n"
           "#ifdef cl_qcom_kernel_cooperative_matrix_conversion\n"
           "#pragma OPENCL EXTENSION cl_qcom_kernel_cooperative_matrix_conversion : enable\n"
           "#endif\n\n";
  }

  // Enable atomic_add used by get_valid_counts. Only needed for OpenCL < 1.1.
  if (enable_atomics_) {
    decl_stream << "#pragma OPENCL EXTENSION cl_khr_global_int32_base_atomics : enable\n"
                   "#pragma OPENCL EXTENSION cl_khr_global_int32_extended_atomics : enable\n\n";
    decl_stream << "__inline float atomic_add_float_emu(volatile __global float* sum, const float "
                   "toAdd) {\n"
                   "float next_value = 0;"
                   "float prev_value = 0;"
                   "do {\n"
                   "prev_value =*(sum);\n"
                   "next_value =prev_value + toAdd;\n"
                   "} while(atomic_cmpxchg((volatile global int *)(sum), *((int*)&prev_value), "
                   "*((int*)&next_value)) != *((int*)&prev_value));\n"
                   "return next_value;\n}\n";
  }

  // Enable OpenCL 1.2 sampler-less texture reads, but utilize
  // provided sampler in OpenCL 2.0.
  if (enable_compliant_texture_reads_) {
    // TODO(csullivan, lunderberg): Extend device attribute querying to support remote devices
    // generically through the device API such that a target can be created from a specific device's
    // attributes and utilized during codegen. Potential generlization of #8127 (c02cafb) for remote
    // devices.
    //
    // E.g. Only provide an image sampler when the local or remote device supports OpenCL 2.0,
    //      see below for context.
    //
    // For backwards compatibility with OpenCL 1.2, sampler-less read_image calls are used.
    // By default in sampler-less read_image calls OpenCL defaults to
    // sampler_ = "CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST";
    // See section 6.12.14.3 Built-in Image Sampler-less Read Functions in the OpenCL 1.2
    // specification. For OpenCL 2.0 it can be preferable to use,
    // sampler_ = "CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST";
    // For now we rely on OpenCL preprocessor directives to utilize the correct behavior
    // depending on the OpenCL version detected at OpenCL compile time.
    decl_stream << "#ifdef __OPENCL_VERSION__\n"
                << "#if __OPENCL_VERSION__ == CL_VERSION_2_0"
                << " || __OPENCL_VERSION__ == CL_VERSION_3_0 \n"
                << "#define READ_IMAGEH(image, sampler, coord) "
                << "read_imageh(image, sampler, coord)\n"
                << "#define READ_IMAGEF(image, sampler, coord) "
                << "read_imagef(image, sampler, coord)\n"
                << "#else\n"
                << "#define READ_IMAGEH(image, sampler, coord) " << "read_imageh(image, coord)\n"
                << "#define READ_IMAGEF(image, sampler, coord) " << "read_imagef(image, coord)\n"
                << "#endif\n"
                << "#endif\n\n";
  }
  return CodeGenC::Finish();
}

void CodeGenOpenCL::BindThreadIndex(const PrimVar& var, const ffi::String& thread_tag) {
  TVM_FFI_ICHECK(!var_idmap_.count(var.get()));
  support::GPUThreadTag ts = support::GPUThreadTag::Parse(thread_tag);
  TVM_FFI_ICHECK_GE(ts.dim_index, 0);
  TVM_FFI_ICHECK_LT(ts.dim_index, 3);
  std::ostringstream os;
  if (ts.rank == 1) {
    os << "get_local_id(" << ts.dim_index << ")";
  } else {
    TVM_FFI_ICHECK_EQ(ts.rank, 0) << "Unsupported OpenCL thread tag " << thread_tag;
    os << "get_group_id(" << ts.dim_index << ")";
  }
  var_idmap_[var.get()] = CastFromTo(os.str(), PrimType::UInt(64), var.ty());
}

void CodeGenOpenCL::PrintType(const PrimType& t, std::ostream& os) {  // NOLINT(*)
  int lanes = t.lanes();
  if (t.IsVoid()) {
    os << "void";
    return;
  }
  if (t == PrimType::Bool()) {
    os << "bool";
    return;
  }
  bool fail = false;
  if (t.code() == DLDataTypeCode::kDLFloat) {
    switch (t.bits()) {
      case 16:
        os << "half";
        enable_fp16_ = true;
        break;
      case 32:
        os << "float";
        break;
      case 64:
        os << "double";
        enable_fp64_ = true;
        break;
      default:
        fail = true;
        break;
    }
    if (!fail && lanes == 1) return;
    if (!fail && ((lanes >= 2 && lanes <= 4) || lanes == 8 || lanes == 16)) {
      os << lanes;
      return;
    }
  } else if (t.MatchesCode(DLDataTypeCode::kDLBool)) {
    os << "uint";
    if (!fail && ((lanes >= 2 && lanes <= 4) || lanes == 8 || lanes == 16)) {
      os << lanes;
      return;
    }
  } else if (t.MatchesCode(DLDataTypeCode::kDLUInt, DLDataTypeCode::kDLInt)) {
    if (t.MatchesCode(DLDataTypeCode::kDLUInt)) {
      os << 'u';
    }
    switch (t.bits()) {
      case 8:
        os << "char";
        break;
      case 16:
        os << "short";
        break;
      case 32:
        os << "int";
        break;
      case 64:
        os << "long";
        break;
      case 1:
        os << "int";
        break;
      default:
        fail = true;
        break;
    }
    if (!fail && lanes == 1) return;
    if (!fail && ((lanes >= 2 && lanes <= 4) || lanes == 8 || lanes == 16)) {
      os << lanes;
      return;
    }
  }
  TVM_FFI_THROW(InternalError) << "Cannot convert type " << ffi::DLDataTypeToString(t->dtype)
                               << " to OpenCL type";
}

void CodeGenOpenCL::PrintType(const Type& type, std::ostream& os) {  // NOLINT(*)
  if (auto* ptr = type.as<PrimTypeObj>()) {
    return PrintType(ffi::GetRef<PrimType>(ptr), os);
  } else if (auto* ptr = type.as<PtrTypeObj>()) {
    if (runtime::IsTextureStorage(ptr->scope)) {
      os << "image2d_array_t";
    } else {
      PrintType(ptr->element_type, os);
      os << '*';
    }
  } else if (IsVoidType(type)) {
    os << "void";
  } else {
    TVM_FFI_THROW(InternalError) << "Type " << type << " does not have a corresponding C Type";
  }
}

void CodeGenOpenCL::PrintVecAddr(const VarObj* buffer, const PrimType& t, PrimExpr base,
                                 std::ostream& os) {  // NOLINT(*)
  const VarObj* buffer_var = buffer;
  PrimType elem_type = t.WithLanes(1);
  if (!HandleTypeMatch(buffer_var, elem_type)) {
    os << '(';
    auto it = alloc_storage_scope_.find(buffer_var);
    if (it != alloc_storage_scope_.end()) {
      PrintStorageScope(it->second, os);
    }
    PrintType(elem_type, os);
    os << "*)";
  }
  os << GetVarID(buffer_var) << " + ";
  PrintExpr(base, os);
}
std::string CodeGenOpenCL::GetVecLoad(const PrimType& t, const VarObj* buffer, PrimExpr base) {
  std::ostringstream os;
  os << "vload" << t.lanes() << "(0, ";
  PrintVecAddr(buffer, t, base, os);
  os << ")";
  return os.str();
}

void CodeGenOpenCL::PrintVecStore(const VarObj* buffer, const PrimType& t, PrimExpr base,
                                  const std::string& value) {
  this->PrintIndent();
  stream << "vstore" << t.lanes() << "(" << value << ", 0, ";
  PrintVecAddr(buffer, t, base, stream);
  stream << ");\n";
}

void CodeGenOpenCL::PrintVecElemLoadExpr(const PrimType& t, int i, const std::string& value,
                                         std::ostream& os) {  // NOLINT(*)
  int lanes = t.lanes();
  TVM_FFI_ICHECK_GT(lanes, 1);
  if (t.bits() == 8 && t.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt) &&
      (lanes == 2 || lanes == 4)) {
    if (i == 0) {
      os << "as_";
      PrintType(t, os);
      os << "((" << (lanes == 2 ? "ushort" : "uint") << ")(";
    } else {
      os << "|";
    }
    os << "((0x000000ffu << " << i * 8 << ") & ((uint)(" << value << ") << " << i * 8 << "))";
    if (i == lanes - 1) os << "))";
    return;
  }
  if (i == 0) {
    // NOTE: opencl print things as (float2)(v0, v1)
    os << "((";
    PrintType(t, os);
    os << ")(";
  }
  os << value;
  if (i != lanes - 1) {
    os << ",";
  } else {
    os << "))";
  }
  return;
}

void CodeGenOpenCL::PrintStorageSync(const CallObj* op) {
  const std::string& sync = op->args[0].as<StringImmObj>()->value;
  if (sync == "warp") {
    this->PrintIndent();
    this->stream << "barrier(CLK_LOCAL_MEM_FENCE);\n";
  } else if (sync == "shared") {
    this->PrintIndent();
    this->stream << "barrier(CLK_LOCAL_MEM_FENCE);\n";
  } else if (sync == "global") {
    TVM_FFI_THROW(InternalError) << "not supported";
  }
}

void CodeGenOpenCL::PrintStorageQualifier(const VarObj* var, std::ostream& os) {
  if (auto it = texture_access_qualifiers_.find(var); it != texture_access_qualifiers_.end()) {
    if (it->second == "texture_read") os << "__read_only ";
    if (it->second == "texture_write") os << "__write_only ";
    return;
  }
  CodeGenC::PrintStorageQualifier(var, os);
}

void CodeGenOpenCL::PrintStorageScope(const runtime::MemoryScope& scope,
                                      std::ostream& os) {  // NOLINT(*)
  static const auto scope_shared = runtime::MemoryScope::Get("shared");
  TVM_FFI_ICHECK(scope != runtime::MemoryScope::Get("warp"))
      << "OpenCL warp storage is unsupported; use explicit per-thread local storage and shuffles";
  if (scope == runtime::MemoryScope::Global()) {
    os << "__global ";
  } else if (scope == scope_shared) {
    os << "__local ";
  }
}

void CodeGenOpenCL::PrintRestrict(const Var& v, std::ostream& os) {
  // Apply restrict qualifer for non-texture types only
  if (auto* ptr = v->ty.as<PtrTypeObj>()) {
    if (!runtime::IsTextureStorage(ptr->scope)) {
      os << ' ' << restrict_keyword_;
    }
  }
}

std::string CodeGenOpenCL::CastFromTo(std::string value, const PrimType& from,
                                      const PrimType& target) {
  if (from == target) return value;
  return CastTo(value, target);
}

std::string CodeGenOpenCL::CastTo(std::string value, const PrimType& target) {
  std::ostringstream os;
  if (target == PrimType::Bool()) {
    os << "(";
    os << "(";
    this->PrintType(target, os);
    os << ")" << value << ")";
    return os.str();
  } else {
    os << "(";
    os << "convert_";
    this->PrintType(target, os);
    os << "(" << value << "))";
    return os.str();
  }
}

void CodeGenOpenCL::Dispatch_(const BindObj* op) {
  if (const auto* call = op->value.as<CallObj>(); call) {
    if (call->op.same_as(tirx::alloc_tensor_op())) return DispatchAllocTensor(op, call);
  }
  CodeGenC::Dispatch_(op);
}

void CodeGenOpenCL::DispatchAllocTensor(const BindObj* op, const CallObj* buffer_call) {
  tvm::Tuple shape = tvm::Tuple(buffer_call->ty_args[0].as_or_throw<tirx::TensorType>()->shape);
  DLDataType dtype = buffer_call->ty_args[0].as_or_throw<tirx::TensorType>()->dtype->dtype;
  TensorVar buffer = op->var.as_or_throw<TensorVar>();
  // Compute constant_size from buffer shape
  size_t constant_size = 1;
  for (const auto& dim : shape->fields) {
    const IntImmObj* dim_imm = dim.as<IntImmObj>();
    TVM_FFI_ICHECK(dim_imm) << "Can only handle constant size stack allocation for now";
    constant_size *= dim_imm->value.as<size_t>().value();
  }
  allocation_size_.insert({buffer.get(), constant_size * PrimType(dtype).lanes()});
  const auto& scope = buffer->ty.as_or_throw<TensorType>()->scope;
  const std::string scope_name = scope.name();
  if (scope_name.rfind("wmma.", 0) == 0) {
    TVM_FFI_CHECK(supports_qcom_cooperative_matrix_, ValueError)
        << "Target does not support QCOM cooperative matrices";
    TVM_FFI_CHECK(scope_name == "wmma.matrix_a" || scope_name == "wmma.matrix_b" ||
                      scope_name == "wmma.accumulator",
                  ValueError)
        << "Unsupported QCOM cooperative matrix scope " << scope_name;
    auto annotations = buffer_call->attrs.as_or_throw<DictAttrs>();
    auto shape_attr = annotations->dict.Get("fragment_shape");
    TVM_FFI_CHECK(shape_attr.has_value(), ValueError) << "Missing fragment_shape annotation";
    std::istringstream shape_stream(shape_attr.value().as_or_throw<ffi::String>());
    FragmentInfo info{};
    char comma1, comma2;
    TVM_FFI_CHECK((shape_stream >> info.m >> comma1 >> info.n >> comma2 >> info.k) &&
                      comma1 == ',' && comma2 == ',' && (shape_stream >> std::ws).eof() &&
                      info.m > 0 && info.n > 0 && info.k > 0,
                  ValueError)
        << "fragment_shape must contain three positive dimensions: m, n, k";
    int rows = scope_name == "wmma.matrix_b" ? info.k : info.m;
    int cols = scope_name == "wmma.matrix_a" ? info.k : info.n;
    PrimType element_type(dtype);
    TVM_FFI_CHECK(element_type.lanes() == 1 &&
                      ((element_type.MatchesCode(DLDataTypeCode::kDLFloat) &&
                        (element_type.bits() == 16 || element_type.bits() == 32)) ||
                       (element_type.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt) &&
                        element_type.bits() == (scope_name == "wmma.accumulator" ? 32 : 8))),
                  ValueError)
        << "QCOM cooperative matrices require FP16/FP32 or 8-bit inputs and 32-bit accumulators";
    TVM_FFI_CHECK(constant_size == static_cast<size_t>(rows) * cols, ValueError)
        << "OpenCL cooperative matrix allocation must contain exactly one fragment";
    fragments_[buffer.get()] = info;
    enable_qcom_cooperative_matrix_ = true;
    alloc_storage_scope_[buffer.get()] = scope;
    PrintIndent();
    PrintType(element_type, stream);
    stream << " __attribute__((qcom_coop_mat(CLK_COOPERATIVE_MATRIX_SCOPE_SUBGROUP_QCOM, " << rows
           << ", " << cols << ", CLK_COOPERATIVE_MATRIX_"
           << (scope_name == "wmma.matrix_a"   ? "A"
               : scope_name == "wmma.matrix_b" ? "B"
                                               : "ACCUMULATOR")
           << "_QCOM))) " << AllocVarID(buffer.get()) << ";\n";
    RegisterHandleType(buffer.get(), element_type);
    return;
  }
  CodeGenC::DispatchAllocTensor(op, buffer_call);
}

const VarObj* CodeGenOpenCL::GetFragment(const Expr& expr) {
  const auto* var = TryUnwrapTextureVar(expr);
  TVM_FFI_CHECK(var && fragments_.count(var), ValueError)
      << "Cooperative matrix operand must refer to an allocated fragment";
  return var;
}

void CodeGenOpenCL::CheckFragmentShape(const VarObj* fragment, const CallObj* call) {
  const auto& info = fragments_.at(fragment);
  for (int i = 1; i <= 3; ++i) {
    const auto* dim = call->args[i].as<IntImmObj>();
    TVM_FFI_CHECK(dim && dim->value == (i == 1   ? info.m
                                        : i == 2 ? info.n
                                                 : info.k),
                  ValueError)
        << "Cooperative matrix call shape does not match fragment_shape";
  }
}

void CodeGenOpenCL::PrintFragment(const Expr& expr, const Expr& index, std::ostream& os) {
  const auto* immediate = index.as<IntImmObj>();
  TVM_FFI_CHECK(immediate && immediate->value == 0, ValueError)
      << "OpenCL cooperative matrices require fragment index zero";
  os << GetVarID(GetFragment(expr));
}

void CodeGenOpenCL::Dispatch_(const CallObj* op, std::ostream& os) {
  const std::string op_name = op->op.as<OpObj>() ? op->op.as<OpObj>()->name : "";
  if (op_name == "tirx.gpu_fill_fragment" || op_name == "tirx.gpu_load_matrix_sync" ||
      op_name == "tirx.gpu_store_matrix_sync") {
    const bool fill = op_name == "tirx.gpu_fill_fragment";
    const bool store = op_name == "tirx.gpu_store_matrix_sync";
    TVM_FFI_ICHECK_EQ(op->args.size(), fill ? 6U : 8U);
    const auto* fragment = GetFragment(op->args[0]);
    CheckFragmentShape(fragment, op);
    if (!store) {
      PrintFragment(op->args[0], op->args[4], os);
      os << " = qcom_coop_mat_" << (fill ? "init(" : "load(");
    } else {
      os << "qcom_coop_mat_store(";
    }
    if (fill) {
      PrimType component = fragment->ty.as_or_throw<TensorType>()->dtype;
      const auto* value_type = op->args[5]->ty.as<PrimTypeObj>();
      TVM_FFI_CHECK(value_type && value_type->dtype.lanes == 1, ValueError)
          << "Cooperative matrix initializer must be scalar";
      if (component.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt)) {
        if (const auto* value = op->args[5].as<IntImmObj>()) {
          const auto integer = value->value.as<int64_t>();
          bool signed_type = component.MatchesCode(DLDataTypeCode::kDLInt);
          int bits = component.bits();
          int64_t minimum = signed_type ? -(int64_t{1} << (bits - 1)) : 0;
          int64_t maximum = (int64_t{1} << (signed_type ? bits - 1 : bits)) - 1;
          TVM_FFI_CHECK(integer && *integer >= minimum && *integer <= maximum, ValueError)
              << "Cooperative matrix initializer is outside its component type range";
        } else {
          TVM_FFI_CHECK(PrimType(value_type->dtype) == component, ValueError)
              << "Integer cooperative matrix initializer must match its component type";
        }
      }
      os << CastFromTo(PrintExpr(op->args[5]), PrimType(value_type->dtype), component);
    } else {
      PrintExpr(op->args[5], os);
    }
    if (store) {
      os << ", ";
      PrintFragment(op->args[0], op->args[4], os);
    }
    if (!fill) {
      const auto* layout = op->args[7].as<StringImmObj>();
      TVM_FFI_CHECK(layout && (layout->value == "row_major" || layout->value == "col_major"),
                    ValueError)
          << "Cooperative matrix layout must be row_major or col_major";
      os << ", CLK_COOPERATIVE_MATRIX_LAYOUT_" << (layout->value == "row_major" ? "ROW" : "COLUMN")
         << "_MAJOR_QCOM, (int)(";
      // The current QCOM compiler requires a 32-bit stride despite the draft's size_t signature.
      const auto* stride = op->args[6].as<IntImmObj>();
      TVM_FFI_CHECK(stride && stride->value > 0 && stride->value <= INT32_MAX, ValueError)
          << "OpenCL cooperative matrix stride must be a positive 32-bit constant";
      PrintExpr(op->args[6], os);
      os << ")";
    }
    os << ")";
  } else if (op_name == "tirx.gpu_mma_sync") {
    TVM_FFI_ICHECK_EQ(op->args.size(), 8U);
    const VarObj* vars[4];
    for (int i = 0; i < 4; ++i) vars[i] = GetFragment(op->args[i * 2]);
    auto dtype = [](const VarObj* var) { return var->ty.as_or_throw<TensorType>()->dtype; };
    auto a_type = dtype(vars[1]);
    auto c_type = dtype(vars[3]);
    bool floating =
        a_type.MatchesCode(DLDataTypeCode::kDLFloat) &&
        (a_type == c_type || (a_type == PrimType::Float(16) && c_type == PrimType::Float(32)));
    bool integer =
        a_type.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt) && a_type.bits() == 8 &&
        c_type.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt) && c_type.bits() == 32;
    TVM_FFI_CHECK(a_type == dtype(vars[2]) && c_type == dtype(vars[0]) && (floating || integer),
                  ValueError)
        << "Unsupported QCOM cooperative matrix multiply type profile";
    for (int i = 0; i < 4; ++i) {
      const auto& info = fragments_.at(vars[i]);
      const auto& expected = fragments_.at(vars[0]);
      auto scope = vars[i]->ty.as_or_throw<TensorType>()->scope.name();
      TVM_FFI_CHECK(info.m == expected.m && info.n == expected.n && info.k == expected.k &&
                        scope == (i == 1   ? "wmma.matrix_a"
                                  : i == 2 ? "wmma.matrix_b"
                                           : "wmma.accumulator"),
                    ValueError)
          << "Cooperative matrix multiply requires matching shapes and A/B/accumulator roles";
    }
    uint32_t mask = 0;
    if (dtype(vars[1]).MatchesCode(DLDataTypeCode::kDLInt)) mask |= 0x10u;
    if (dtype(vars[2]).MatchesCode(DLDataTypeCode::kDLInt)) mask |= 0x20u;
    if (dtype(vars[3]).MatchesCode(DLDataTypeCode::kDLInt)) mask |= 0x40u;
    if (dtype(vars[0]).MatchesCode(DLDataTypeCode::kDLInt)) mask |= 0x80u;
    PrintFragment(op->args[0], op->args[1], os);
    os << " = qcom_coop_mat_mulAdd(";
    for (int i = 1; i < 4; ++i) {
      if (i != 1) os << ", ";
      PrintFragment(op->args[i * 2], op->args[i * 2 + 1], os);
    }
    os << ", " << mask << "u)";
  } else if (op_name == "tirx.gpu_construct_coopmat_qcom" ||
             op_name == "tirx.gpu_deconstruct_coopmat_qcom") {
    TVM_FFI_ICHECK_EQ(op->args.size(), 5U);
    const auto* fragment = GetFragment(op->args[0]);
    CheckFragmentShape(fragment, op);
    const auto* array = TryUnwrapTextureVar(op->args[4]);
    const auto* array_type = array ? array->ty.as<TensorTypeObj>() : nullptr;
    auto fragment_type = fragment->ty.as_or_throw<TensorType>();
    TVM_FFI_CHECK(array_type && array_type->shape.size() == 1 &&
                      array_type->scope == runtime::MemoryScope::Get("local") &&
                      allocation_size_.count(array),
                  ValueError)
        << "QCOM conversion requires an allocated flat local tensor";
    auto scalar_type = array_type->dtype.WithLanes(1);
    TVM_FFI_CHECK(scalar_type == fragment_type->dtype, ValueError)
        << "QCOM conversion requires matching floating-point or integer array and fragment types";
    TVM_FFI_CHECK(array_type->dtype.lanes() != 3, ValueError)
        << "QCOM conversion does not support padded three-lane vectors";
    const auto& info = fragments_.at(fragment);
    auto scope = fragment_type->scope.name();
    int length = scope == "wmma.accumulator" ? info.n : info.k;
    // The shipping qcom_reqd_sub_group_size("full") contract uses 64 lanes.
    TVM_FFI_CHECK((scope == "wmma.matrix_b" ? info.n : info.m) <= 64 &&
                      (scope != "wmma.accumulator" || info.n <= 64),
                  ValueError)
        << "QCOM conversion requires the 64-lane subgroup to cover matrix dimensions";
    TVM_FFI_CHECK(scope == "wmma.accumulator" || length == 256 / scalar_type.bits(), ValueError)
        << "QCOM matrix A/B conversion requires K=256/component bits";
    TVM_FFI_CHECK(length % array_type->dtype.lanes() == 0 &&
                      allocation_size_.at(array) >= static_cast<size_t>(length),
                  ValueError)
        << "QCOM conversion local array is too small or has incompatible vector width";
    const bool construct = op_name == "tirx.gpu_construct_coopmat_qcom";
    if (construct) os << GetVarID(fragment) << " = ";
    os << (construct ? "qcom_coop_mat_init(" : "qcom_coop_mat_extract_array(");
    os << "(";
    PrintType(scalar_type, os);
    os << "*)" << GetVarID(array);
    if (!construct) os << ", " << GetVarID(fragment);
    os << ")";
  } else if (op->op.same_as(tirx::address_of_op())) {
    // Overload tvm_address_of to add storage scope (e.g. __global).
    const TensorLoadObj* load = op->args[0].as<TensorLoadObj>();
    TVM_FFI_ICHECK(op->args.size() == 1 && load);
    TVM_FFI_ICHECK_EQ(load->indices.size(), 1)
        << "CodeGenOpenCL only supports flat memory allocations.";
    os << "((";
    auto it = alloc_storage_scope_.find(load->source.as_or_throw<tvm::tirx::TensorVar>().get());
    if (it != alloc_storage_scope_.end()) {
      PrintStorageScope(it->second, os);
    }
    this->PrintType(load->ty.as_or_throw<PrimType>().WithLanes(1), os);
    os << " *)" << this->GetVarID(load->source.as_or_throw<tvm::tirx::TensorVar>().get()) << " + ";
    this->PrintExpr(load->indices[0], os);
    os << ')';
  } else if (op->op.same_as(backend::opencl::texture2d_store_op())) {
    TextureArgument texture = UnwrapTextureArgument(op->args[0]);
    const int channel_size = op->args[4].as_or_throw<IntImm>()->value.as<int>().value();
    TVM_FFI_ICHECK(channel_size == 64 || channel_size == 128)
        << "Unsupported Channel Size: " << channel_size;
    PrimType channel_type(runtime::GetChannelType(channel_size));

    PrimType buffer_type = texture.pointer_type->element_type.as_or_throw<PrimType>();
    std::stringstream ss;
    this->PrintExpr(op->args[5].as_or_throw<PrimExpr>(), ss);
    std::string value;
    value = this->SSAGetID(ss.str(), buffer_type.WithLanes(channel_size / buffer_type.bits()),
                           SideEffect(op->args[5]) == CallEffectKind::kPure);
    if (channel_size == 64) {
      os << "write_imageh(";
    } else if (channel_size == 128) {
      os << "write_imagef(";
    } else {
      TVM_FFI_THROW(InternalError) << "Unsupported Channel Size: " << channel_size;
    }
    os << this->GetVarID(texture.var);
    os << ", ";
    os << "(int4)(";
    this->PrintExpr(op->args[1].as_or_throw<PrimExpr>(), os);
    os << ", ";
    this->PrintExpr(op->args[2].as_or_throw<PrimExpr>(), os);
    os << ", ";
    this->PrintExpr(op->args[3].as_or_throw<PrimExpr>(), os);
    os << ", ";
    this->PrintExpr(IntImm::Int32(0), os);
    os << "), ";
    os << "as_";
    this->PrintType(channel_type, os);
    os << "(" << value << ")";
    os << ")";
  } else if (op->op.same_as(backend::opencl::texture2d_load_op())) {
    TextureArgument texture = UnwrapTextureArgument(op->args[0]);
    enable_compliant_texture_reads_ = true;
    std::stringstream ss;
    const int channel_size = op->args[4].as_or_throw<IntImm>()->value.as<int>().value();
    PrimType op_ty = op->ty.as_or_throw<PrimType>();
    const int data_lanes = channel_size / op_ty.bits();
    TVM_FFI_ICHECK(channel_size == 64 || channel_size == 128)
        << "Unsupported Channel Size: " << channel_size;
    ss << "as_";
    this->PrintType(op_ty.WithLanes(data_lanes), ss);
    ss << "(";
    if (channel_size == 64) {
      ss << "READ_IMAGEH(";
    } else if (channel_size == 128) {
      ss << "READ_IMAGEF(";
    } else {
      TVM_FFI_THROW(InternalError) << "Unsupported Channel Size: " << channel_size;
    }
    ss << this->GetVarID(texture.var);
    ss << ", ";
    ss << "image_sampler, ";
    ss << "((int4)(";
    this->PrintExpr(op->args[1].as_or_throw<PrimExpr>(), ss);
    ss << ", ";
    this->PrintExpr(op->args[2].as_or_throw<PrimExpr>(), ss);
    ss << ", ";
    this->PrintExpr(op->args[3].as_or_throw<PrimExpr>(), ss);
    ss << ", ";
    this->PrintExpr(IntImm::Int32(0), ss);
    ss << "))))";

    // An earlier image read may precede a write to the same texture.
    std::string rhs = SSAGetID(ss.str(), op_ty.WithLanes(data_lanes), /*can_reuse=*/false);
    if (auto ramp = op->args.back().as<prim::RampObj>()) {
      const auto* base = ramp->base.as<IntImmObj>();
      const auto* lanes_imm = ramp->lanes.as<IntImmObj>();
      auto lanes = lanes_imm ? lanes_imm->value.as<int>() : std::nullopt;
      const auto* stride = ramp->stride.as<IntImmObj>();
      if (base && lanes.has_value() && stride && base->value == 0 && *lanes == data_lanes &&
          stride->value == 1) {
        os << rhs;
      } else if (lanes.has_value() && stride && stride->value == 1) {
        os << "(*(";
        this->PrintType(op_ty.WithLanes(*lanes), os);
        os << "*)";
        os << "((";
        this->PrintType(op_ty.WithLanes(1), os);
        os << "*)&" << rhs << " + ";
        this->PrintExpr(ramp->base, os);
        os << "))";
      } else {
        TVM_FFI_THROW(InternalError) << "Unsupported Texture Load Args";
      }
    } else {
      os << "((";
      this->PrintType(op_ty.WithLanes(1), os);
      os << "*)&" << rhs << ")[";
      this->PrintExpr(op->args.back().as_or_throw<PrimExpr>(), os);
      os << "]";
    }
  } else if (op->op.same_as(builtin_call_extern_) || op->op.same_as(builtin_call_pure_extern_)) {
    auto func = op->args[0].as_or_throw<StringImm>();
    // Enable atomics extension if used.
    if (func->value == "atomic_add" &&
        op->ty.as_or_throw<PrimType>().code() == DLDataTypeCode::kDLFloat) {
      enable_atomics_ = true;
      ffi::Array<Expr> args = op->args;
      this->PrintCallExtern(op->ty, "atomic_add_float_emu", args, true, os);
    } else if (func->value == "nearbyint") {
      ffi::Array<Expr> args = op->args;
      this->PrintCallExtern(op->ty, "rint", args, true, os);
    } else {
      if (func->value == "atomic_add") {
        enable_atomics_ = true;
      }
      CodeGenC::Dispatch_(op, os);
    }
  } else {
    CodeGenC::Dispatch_(op, os);
  }
}

void CodeGenOpenCL::Dispatch_(const prim::BroadcastObj* op, std::ostream& os) {  // NOLINT(*)
  std::string v = PrintExprToSSA(op->value);
  int lanes = op->ty.as_or_throw<PrimType>().lanes();
  os << "((";
  PrintType(op->ty.as_or_throw<PrimType>(), os);
  os << ")(";
  for (int i = 0; i < lanes; ++i) {
    if (i != 0) os << ", ";
    os << v;
  }
  os << "))";
}

void CodeGenOpenCL::Dispatch_(const prim::RampObj* op, std::ostream& os) {  // NOLINT(*)
  std::string base = PrintExprToSSA(op->base);
  std::string stride = PrintExprToSSA(op->stride);
  os << "((";
  PrintType(op->ty.as_or_throw<PrimType>(), os);
  os << ")(";
  int lanes = op->ty.as_or_throw<PrimType>().lanes();
  for (int i = 0; i < lanes; i++) {
    os << "(" << base << ")+(" << stride << "*" << i << ")";
    if (i != lanes - 1) os << ", ";
  }
  os << "))";
}

void CodeGenOpenCL::Dispatch_(const FloatImmObj* op, std::ostream& os) {  // NOLINT(*)
  if (std::isinf(op->value)) {
    if (op->value < 0) {
      os << "-";
    }
    os << "INFINITY";
  } else if (std::isnan(op->value)) {
    os << "NAN";
  } else {
    CodeGenC::Dispatch_(op, os);
  }
}

template <typename T>
inline void PrintBinaryExpr(const T* op, const char* opstr, std::ostream& os, CodeGenOpenCL* p) {
  if (op->ty.template as_or_throw<PrimType>().lanes() == 1) {
    os << opstr << "((";
    p->PrintType(op->a.ty(), os);
    os << ")";
    p->PrintExpr(op->a, os);
    os << ", (";
    p->PrintType(op->b.ty(), os);
    os << ")";
    p->PrintExpr(op->b, os);
    os << ')';
  } else {
    p->PrintVecBinaryOp(opstr, op->ty.template as_or_throw<PrimType>(), op->a, op->b, os);
  }
}

void CodeGenOpenCL::Dispatch_(const prim::MinObj* op, std::ostream& os) {
  PrintBinaryExpr(op, "min", os, this);
}

void CodeGenOpenCL::Dispatch_(const prim::MaxObj* op, std::ostream& os) {
  PrintBinaryExpr(op, "max", os, this);
}

void CodeGenOpenCL::Dispatch_(const prim::ModObj* op, std::ostream& os) {  // NOLINT(*)
  std::string opstr;
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  if (op_ty.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt)) {
    opstr = "%";
  } else {
    TVM_FFI_ICHECK(op_ty.code() == DLDataTypeCode::kDLFloat)
        << "Expected floating point or integer dtype in Mod, but got "
        << ffi::DLDataTypeToString(op->ty.as_or_throw<PrimType>()->dtype);
    opstr = "fmod";
  }
  if (op_ty.lanes() == 1) {
    if (isalpha(opstr.c_str()[0])) {
      os << opstr.c_str() << '(';
      this->PrintExpr(op->a, os);
      os << ", ";
      this->PrintExpr(op->b, os);
      os << ')';
    } else {
      os << '(';
      this->PrintExpr(op->a, os);
      os << ' ' << opstr.c_str() << ' ';
      this->PrintExpr(op->b, os);
      os << ')';
    }
  } else {
    this->PrintVecBinaryOp(opstr.c_str(), op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
  }
}

void CodeGenOpenCL::Dispatch_(const prim::AndObj* op, std::ostream& os) {
  std::ostringstream oss;
  os << "(";
  this->PrintExpr(op->a, oss);
  os << CastTo(oss.str(), op->ty.as_or_throw<PrimType>());
  oss.str("");
  os << " && ";
  this->PrintExpr(op->b, oss);
  os << CastTo(oss.str(), op->ty.as_or_throw<PrimType>());
  os << ")";
}

void CodeGenOpenCL::Dispatch_(const prim::OrObj* op, std::ostream& os) {
  std::ostringstream oss;
  os << "(";
  this->PrintExpr(op->a, oss);
  os << CastTo(oss.str(), op->ty.as_or_throw<PrimType>());
  oss.str("");
  os << " || ";
  this->PrintExpr(op->b, oss);
  os << CastTo(oss.str(), op->ty.as_or_throw<PrimType>());
  os << ")";
}

void CodeGenOpenCL::Dispatch_(const prim::SelectObj* op, std::ostream& os) {
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  std::ostringstream oss;
  os << "select(";
  PrintExpr(op->false_value, oss);
  os << CastFromTo(oss.str(), op->false_value.ty(), op_ty);
  oss.str("");
  os << ", ";
  PrintExpr(op->true_value, oss);
  os << CastFromTo(oss.str(), op->true_value.ty(), op_ty);
  oss.str("");
  os << ", ";
  PrintExpr(op->condition, oss);
  if (op_ty.code() == DLDataTypeCode::kDLFloat) {
    os << CastTo(oss.str(), PrimType::Int(op_ty.bits(), op_ty.lanes()));
  } else {
    os << CastFromTo(oss.str(), op->condition.ty(), op_ty);
  }
  os << ")";
}

void CodeGenOpenCL::SetTextureScope(
    const std::unordered_map<const VarObj*, std::string>& scope) {  // NOLINT(*)
  for (auto& texture : scope) {
    texture_access_qualifiers_.insert(texture);
  }
}

ffi::Module BuildOpenCL(IRModule mod, Target target) {
  bool output_ssa = false;

  ffi::Map<GlobalVar, Function> functions;
  for (auto [gvar, base_func] : mod->functions) {
    TVM_FFI_ICHECK(base_func->IsInstance<FunctionObj>()) << "CodeGenOpenCL: Can only take Function";
    auto function = base_func.as_or_throw<Function>();
    auto calling_conv = function->GetAttr(tvm::attr::kCallingConv);
    TVM_FFI_ICHECK(calling_conv.has_value())
        << "CodeGenOpenCL: expected kCallingConv attribute to be set.";
    TVM_FFI_ICHECK(calling_conv.value() == CallingConv::kDeviceKernelLaunch)
        << "CodeGenOpenCL: expect calling_conv equals CallingConv::kDeviceKernelLaunch, but got "
        << static_cast<int>(calling_conv.value());
    functions.Set(gvar, function);
  }

  std::stringstream code;
  const auto fpostproc = tvm::ffi::Function::GetGlobal("tvm_callback_opencl_postproc");
  for (auto [gvar, function] : functions) {
    code << "// Function: " << gvar->name_hint << std::endl;
    CodeGenOpenCL cg(target);
    cg.Init(output_ssa);
    cg.AddFunction(gvar, function);
    std::string fsource = cg.Finish();
    if (fpostproc) {
      fsource = (*fpostproc)(fsource, target).cast<std::string>();
    }
    code << fsource;
  }

  // The aggregated OpenCL C source dump is preserved in the in-memory
  // source map keyed by "cl" — only used by InspectSource and never
  // serialized.
  std::string code_str = code.str();
  ffi::Map<ffi::String, ffi::String> source;
  source.Set("cl", code_str);
  return target::OpenCLModuleCreateWithFallback(ffi::Bytes(code_str), ffi::String("cl"),
                                                ExtractFuncInfo(mod), std::move(source));
}

void RegisterOpenCLCodegen() {
  static bool registered = false;
  if (registered) return;
  registered = true;

  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("target.build.opencl", BuildOpenCL);
}

runtime::MemoryScope DeviceScopeCompatibilityFromTarget(Target target,
                                                        runtime::MemoryScope memory_scope) {
  bool is_adreno = target->HasKey("adreno");
  if (is_adreno) {
    return runtime::MemoryScope::Global();
  }
  return memory_scope;
}

void RegisterOpenCLDeviceScopeCompatibility() {
  static bool registered = false;
  if (registered) return;
  registered = true;

  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("DeviceScopeCompatibility.opencl", DeviceScopeCompatibilityFromTarget);
}

}  // namespace codegen
}  // namespace tvm
