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

/*! \file lower_host_launch.cc
 *  \brief Lower checked CUDA calls and named launches to ordinary host IR.
 */
#include <tvm/ffi/extra/structural_mutate.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/analysis.h>
#include <tvm/ir/function.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/unique_name_supply.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>

#include "../../../tirx/transform/ir_utils.h"
#include "../launch/launch_plan.h"

// The compiler also builds without a CUDA toolkit. When headers are available,
// verify the fixed Linux LP64 ABI used by both emitters without linking CUDA.
#if defined(__linux__) && defined(__LP64__) && __has_include(<cuda.h>)
#include <cuda.h>
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
static_assert(sizeof(CUlaunchConfig) == 56 && alignof(CUlaunchConfig) <= 8);
static_assert(offsetof(CUlaunchConfig, gridDimX) == 0 && offsetof(CUlaunchConfig, gridDimY) == 4 &&
              offsetof(CUlaunchConfig, gridDimZ) == 8 &&
              offsetof(CUlaunchConfig, blockDimX) == 12 &&
              offsetof(CUlaunchConfig, blockDimY) == 16 &&
              offsetof(CUlaunchConfig, blockDimZ) == 20 &&
              offsetof(CUlaunchConfig, sharedMemBytes) == 24 &&
              offsetof(CUlaunchConfig, hStream) == 32 && offsetof(CUlaunchConfig, attrs) == 40 &&
              offsetof(CUlaunchConfig, numAttrs) == 48);
static_assert(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES == 1 &&
              CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES == 8 &&
              CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK == 8 &&
              CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN == 97);
#endif
#endif

namespace tvm::tirx::transform {
namespace {
using namespace tvm::prim;
using Stmts = ffi::Array<Stmt>;
using Args = ffi::Array<Expr>;

Expr Handle(Expr value) { return tirx::reinterpret(PtrType::VoidPtrType(), value); }

PrimExpr Word(Expr value) {
  return tirx::reinterpret(PrimType::UInt(64), value).as_or_throw<PrimExpr>();
}

TensorVar View(Stmts* stmts, const char* name, PrimType dtype, int count, Expr data) {
  TensorVar view(name, TensorType({IntImm::Int32(count)}, dtype, {}, 8));
  stmts->push_back(Bind(view, Call(view.ty(), decl_tensor_op(), {data}, {}, {view.ty()})));
  return view;
}

// Aligned host stack storage, even inside a CUDA device_context. One word fits
// every supported scalar. Give each kernel argument its own addressable slot.
TensorVar Stack(Stmts* stmts, const char* name, PrimType dtype, int count = 1) {
  return View(stmts, name, dtype, count,
              Call(PtrType(PrimType::Int(64)), stack_alloca_op(),
                   {StringImm("shape"), IntImm::Int32(count)}));
}

Stmt Fail() { return Evaluate(Call(PrimType::Void(), throw_last_error_op(), {})); }

Call External(Type ty, const char* header, ffi::String name, const Args& args) {
  Args operands{StringImm(name)};
  for (const auto& arg : args) operands.push_back(arg);
  return Call(ty, call_extern_op(), operands, DictAttrs({{"c_header", ffi::String(header)}}));
}

enum class API { kDriver, kRuntime };

// The error-string lookups themselves are raw calls. A failed lookup must
// neither recurse nor overwrite the original failing API's name.
void CheckStatus(Stmts* stmts, API api, ffi::String name, PrimExpr status) {
  const char* header = api == API::kDriver ? "cuda.h" : "cuda_runtime_api.h";
  Stmts fail;
  auto parts = Stack(&fail, "error_parts", PrimType::UInt(64), 2);
  fail.push_back(TensorStore(parts, {0}, Word(Handle(StringImm(name + ": ")))));
  if (api == API::kRuntime) {
    auto message = External(PtrType::VoidPtrType(), header, "cudaGetErrorString", {status});
    fail.push_back(TensorStore(parts, {1}, Word(message)));
  } else {
    Expr dest = Call(PtrType(PrimType::UInt(64)), address_of_op(), {TensorLoad(parts, {1})});
    auto lookup = External(PrimType::Int(32), header, "cuGetErrorString", {status, Handle(dest)});
    fail.push_back(If(lookup.as_or_throw<PrimExpr>() != 0,
                      TensorStore(parts, {1}, Word(Handle(StringImm("unknown CUDA error"))))));
  }
  fail.push_back(
      Evaluate(External(PrimType::Void(), "tvm/ffi/c_api.h", "TVMFFIErrorSetRaisedFromCStrParts",
                        {StringImm("RuntimeError"), Handle(parts.data()), IntImm::Int32(2)})));
  fail.push_back(Fail());
  stmts->push_back(If(status != 0, SeqStmt(fail)));
}

void CheckedCall(Stmts* stmts, API api, ffi::String name, const Args& args,
                 PrimVar status = PrimVar("status", PrimType::Int(32))) {
  const char* header = api == API::kDriver ? "cuda.h" : "cuda_runtime_api.h";
  stmts->push_back(Bind(status, External(status.ty(), header, name, args)));
  CheckStatus(stmts, api, name, status);
}

void Require(Stmts* stmts, PrimExpr condition, const std::string& message) {
  stmts->push_back(AssertStmt(condition, StringImm("ValueError"), {StringImm(message)}));
}

PrimExpr Argument(Expr arg, const std::string& kernel, int index) {
  if (const auto* ptr = arg->ty.as<PtrTypeObj>();
      ptr && !ptr->element_type.as<TensorMapTypeObj>()) {
    return Word(arg);
  }
  if (auto dtype = arg->ty.as<PrimType>()) {
    if (*dtype == PrimType::BFloat(16)) return arg.as_or_throw<PrimExpr>();
    for (int bits : {8, 16, 32, 64}) {
      if (*dtype == PrimType::Int(bits) || *dtype == PrimType::UInt(bits) ||
          (bits >= 16 && *dtype == PrimType::Float(bits))) {
        return arg.as_or_throw<PrimExpr>();
      }
    }
  }
  TVM_FFI_THROW(ValueError) << "Unsupported direct CUDA kernel argument type for " << kernel
                            << " argument " << index << ": " << arg->ty;
}

Expr Parameters(Stmts* stmts, const std::string& kernel, const Args& args, int count) {
  if (!count) return ConstHandle(0);
  auto pointers = Stack(stmts, "parameters", PrimType::UInt(64), count);
  for (int i = 0; i < count; ++i) {
    PrimExpr value = Argument(args[1 + i], kernel, 1 + i);
    auto slot = Stack(stmts, "arg", value.ty());
    stmts->push_back(TensorStore(slot, {0}, value));
    stmts->push_back(TensorStore(pointers, {i}, Word(slot.data())));
  }
  return Handle(pointers.data());
}

// Legacy launches turn an explicit zero extent into one. Never apply that
// convention to a block size that still divides another host operand.
bool IsDivisor(const Args& args, const PrimExpr& extent) {
  auto visit = [&](const PrimExpr& divisor) -> ffi::Expected<ffi::WalkResult> {
    auto found = ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        divisor, [&](const PrimExpr& expr) -> ffi::Expected<ffi::WalkResult> {
          return prim::ExprDeepEqual()(expr, extent) ? ffi::WalkResult::Interrupt()
                                                     : ffi::WalkResult::Advance();
        });
    return found ? ffi::WalkResult::Interrupt() : ffi::WalkResult::Advance();
  };
  return ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
             args, [&](const DivObj* op) { return visit(op->b); },
             [&](const ModObj* op) { return visit(op->b); },
             [&](const FloorDivObj* op) { return visit(op->b); },
             [&](const FloorModObj* op) { return visit(op->b); })
      .has_value();
}

PrimExpr Dimension(Stmts* stmts, const std::string& kernel, std::string field, Expr expr,
                   bool zero_is_one = false) {
  auto ty = expr->ty.as<PrimType>();
  TVM_FFI_CHECK(ty && ty.value().IsScalar() && ty.value().MatchesCode(kDLInt, kDLUInt), ValueError)
      << kernel << " requires an integer for " << field << ", got " << expr->ty;
  bool shared = field == "dynamic_smem_bytes";
  bool block = field.starts_with("block.");
  std::string error = shared ? "Invalid shared memory size" : "Invalid CUDA launch dimension";
  error += " for " + kernel + ". " + field;
  std::replace(field.begin(), field.end(), '.', '_');
  PrimVar value(field, PrimType::Int(64));
  stmts->push_back(Bind(value, prim::cast(expr.as_or_throw<PrimExpr>(), value.ty())));
  bool nonnegative = shared || zero_is_one;
  Require(stmts, value >= (nonnegative ? 0 : 1),
          error + (nonnegative ? " must be nonnegative" : " must be positive"));
  Require(stmts, value <= IntImm::Int64(block ? 1024 : UINT32_MAX),
          error + (block ? " must be at most 1024" : " must fit in uint32"));
  if (zero_is_one) return Select(value == 0, IntImm::Int64(1), value);
  return value;
}

using Cubins = ffi::Map<ffi::String, ffi::Bytes>;
using KernelImages = ffi::Map<ffi::String, ffi::String>;

// Bind names while they still unambiguously refer to user calls. SplitHostDevice
// subsequently emits bare device symbols, including for existing GlobalVars.
IRModule BindCUDAHostCalls(IRModule mod, Cubins images, bool bind_packed) {
  auto bind = [&](const Call& call) -> ffi::UnchangedOr<ffi::Any> {
    if (!call->op.same_as(call_ffi_kernel_op())) return ffi::Unchanged();
    if (images.empty() || !IsConfiguredKernelCall(call.get())) {
      if (bind_packed) return ffi::Any(LowerPackedKernelCall(call));
      return ffi::Unchanged();
    }
    TVM_FFI_CHECK(!call->args.empty() && call->args[0].as<StringImmObj>(), ValueError)
        << "Direct host compilation requires a named CUDA kernel";
    std::string name = call->args[0].as<StringImmObj>()->value;
    auto dot = name.find('.');
    if (dot != std::string::npos) {
      auto symbol = name.substr(0, dot);
      TVM_FFI_CHECK(!symbol.empty() && images.count(symbol), ValueError)
          << "Unknown cubin symbol '" << symbol << "' for CUDA kernel " << name
          << ". Declare it in cuda.cubin";
      return ffi::Unchanged();
    }
    TVM_FFI_CHECK(images.size() == 1, ValueError)
        << "Ambiguous CUDA kernel " << name << ". Use 'cubin." << name
        << "' to select an image from cuda.cubin";
    // Raw bytes have the empty symbol. The separator still identifies a user entry.
    auto symbol = (*images.begin()).first;
    Call result = call;
    result.CopyOnWrite()->args.Set(0, StringImm(symbol + "." + name));
    return ffi::Any(result);
  };
  return ffi::StructuralMap<ffi::WalkOrder::kPostOrder>(std::move(mod), bind)
      .as_or_throw<IRModule>();
}

struct Libraries {
  KernelImages generated;
  UniqueNameSupply names;
  std::map<std::string, GlobalVar> used;

  std::pair<GlobalVar, StringImm> Resolve(std::string name) {
    auto dot = name.find('.');
    std::string symbol;
    if (dot == std::string::npos) {
      TVM_FFI_CHECK(generated.count(name), ValueError) << "Unknown generated CUDA kernel " << name;
      symbol = generated.at(name);
    } else {
      symbol = name.substr(0, dot);
      name.erase(0, dot + 1);
    }
    auto it = used.find(symbol);
    if (it == used.end()) {
      std::string suffix = symbol.empty() ? "" : "_" + symbol;
      it = used.emplace(symbol, GlobalVar(names->FreshName("__tirx_load_library" + suffix))).first;
    }
    return {it->second, StringImm(name)};
  }
};

Stmt LowerLaunch(const CallObj* call, Libraries* libraries, const Function& launch) {
  auto* attrs = call->attrs.as<CallFFIKernelAttr>();
  const auto& args = call->args;
  TVM_FFI_CHECK(attrs && !args.empty() && args[0].as<StringImmObj>(), ValueError)
      << "Direct host compilation requires a named CUDA kernel";
  std::string kernel = args[0].as<StringImmObj>()->value;
  auto [init, entry] = libraries->Resolve(kernel);
  bool generated = kernel.find('.') == std::string::npos;
  if (kernel.starts_with(".")) kernel.erase(0, 1);
  // SplitHostDevice emits typed fields for device_entry and legacy tags for
  // launch_thread. Decode both with the runtime and cuda_host ABI rules.
  tvm_cuda_launch::PackedLaunchPlan plan(attrs->launch_fields, attrs->launch_params,
                                         attrs->kernel_attrs);
  // Device codegen has already consumed these compilation hints. Keep
  // rejecting attributes with host requirements that we cannot enforce.
  for (const auto& [key, value] : attrs->kernel_attrs) {
    if (key == "required_block_size" && !value) continue;
    TVM_FFI_CHECK(generated && (key == "min_blocks_per_sm" || key == "max_blocks_per_cluster" ||
                                key == "max_registers_per_thread"),
                  ValueError)
        << "Unsupported direct CUDA kernel attribute for " << kernel << ": " << key;
  }
  TVM_FFI_CHECK(!plan.requirements.required_block_size, ValueError)
      << "Unsupported direct CUDA kernel attribute for " << kernel << ": required_block_size";
  size_t split = plan.LaunchBegin(args.size(), attrs->num_kernel_args);
  TVM_FFI_CHECK_LE(split - 1, INT32_MAX, ValueError) << "Too many CUDA arguments for " << kernel;
  using tvm_cuda_launch::Field;
  using tvm_cuda_launch::kFields;
  using tvm_cuda_launch::Option;
  std::array<ffi::Optional<Expr>, kFields.size()> fields{};
  for (const auto& operand : plan.operands) {
    auto index = static_cast<size_t>(operand.field);
    auto option = kFields[index].option;
    TVM_FFI_CHECK(
        operand.index >= 0 && (option == Option::kGrid || option == Option::kBlock ||
                               option == Option::kDynamicSmemBytes || option == Option::kStream),
        ValueError)
        << "Unsupported direct CUDA launch attributes for " << kernel << ": "
        << kFields[index].name;
    fields[index] = args[split + operand.index];
  }
  Stmts stmts;
  auto dimensions = [&](Field first) {
    ffi::Array<PrimExpr> dims;
    for (size_t axis = 0; axis < 3; ++axis) {
      auto index = static_cast<size_t>(first) + axis;
      auto name = kFields[index].name;
      if (auto extent = fields[index]) {
        bool normalize = plan.legacy && (first == Field::kGridX ||
                                         !IsDivisor(args, extent.value().as_or_throw<PrimExpr>()));
        dims.push_back(Dimension(&stmts, kernel, name, *extent, normalize));
      } else {
        TVM_FFI_CHECK(plan.legacy, ValueError)
            << "Missing CUDA launch dimension " << name << " for " << kernel;
        dims.push_back(IntImm::Int64(1));
      }
    }
    return dims;
  };
  // A grid expression can divide by the block width. Validate the block first.
  auto block = dimensions(Field::kBlockX);
  Require(&stmts, block[0] * block[1] * block[2] <= 1024,
          kernel + " block must contain at most 1024 threads");
  auto grid = dimensions(Field::kGridX);
  PrimExpr shared = IntImm::Int64(0);
  if (auto bytes = fields[static_cast<size_t>(Field::kDynamicSmemBytes)]) {
    shared = Dimension(&stmts, kernel, "dynamic_smem_bytes", *bytes);
  }
  auto stream = fields[static_cast<size_t>(Field::kStream)];
  TVM_FFI_CHECK(!stream || (*stream)->ty.as<PtrTypeObj>(), ValueError)
      << kernel << " requires a pointer or handle for stream";

  // Argument expressions may also divide by the block width. Pack them only
  // after validating the launch. An explicit null stream differs from omission.
  Expr params = Parameters(&stmts, kernel, args, static_cast<int>(split - 1));
  Expr init_ptr = Call(PtrType::VoidPtrType(), address_of_op(), {init});
  Args actuals{init_ptr, StringImm(init->name_hint), entry, params};
  for (const auto& extent : grid) actuals.push_back(extent);
  for (const auto& extent : block) actuals.push_back(extent);
  actuals.push_back(shared);
  actuals.push_back(IntImm::Bool(stream.has_value()));
  actuals.push_back(stream ? *stream : ConstHandle(0));
  TVM_FFI_ICHECK_EQ(launch->params.size(), actuals.size());
  stmts.push_back(tirx::BindTrailingParams(launch, actuals)->body);
  return SeqStmt(stmts, call->loc);
}

bool IsChecked(const CallObj* call) {
  const auto* attrs = call->attrs.as<DictAttrsObj>();
  return call->op.same_as(call_extern_op()) && attrs && attrs->dict.count("cuda_check");
}

bool HasCheckedCalls(const IRModule& mod) {
  auto found = ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      mod, [](const CallObj* call) -> ffi::Expected<ffi::WalkResult> {
        return IsChecked(call) ? ffi::WalkResult::Interrupt() : ffi::WalkResult::Advance();
      });
  return found.has_value();
}

// Only a direct pointer operand can borrow a local allocation. Check this before
// argument packing obscures which stream uses the pointer. An allocation site
// owns one cleanup slot, so it must execute at most once per host invocation.
class WorkspacePlan : public StmtExprVisitor {
 public:
  struct Buffer {
    int slot;
    bool used{false};
    ffi::Optional<Expr> stream;
  };
  std::map<const VarObj*, Buffer> buffers;

 private:
  int loop_depth_{0};

  static bool IsNullStream(const Expr& stream) {
    auto* call = stream.as<CallObj>();
    return call && call->op.same_as(reinterpret_op()) && call->args.size() == 1 &&
           call->args[0].as<IntImmObj>() && call->args[0].as<IntImmObj>()->value == 0;
  }

  ffi::Optional<VisitInterrupt> Visit_(const ForObj* op) final {
    ++loop_depth_;
    auto result = StmtExprVisitor::Visit_(op);
    --loop_depth_;
    return result;
  }

  ffi::Optional<VisitInterrupt> Visit_(const WhileObj* op) final {
    ++loop_depth_;
    auto result = StmtExprVisitor::Visit_(op);
    --loop_depth_;
    return result;
  }

  ffi::Optional<VisitInterrupt> Visit_(const BindObj* op) final {
    auto* call = op->value.as<CallObj>();
    if (call && call->op.same_as(alloc_tensor_op())) {
      auto tensor = op->var.as_or_throw<TensorVar>();
      TVM_FFI_CHECK(loop_depth_ == 0 && tensor.scope() == runtime::MemoryScope::Global() &&
                        tensor.ty()->HasDefaultLayout() && tensor.dtype().IsScalar() &&
                        tensor.dtype().bits() % 8 == 0 && tensor.ty()->data_alignment <= 256,
                    ValueError)
          << "Standalone CUDA workspace needs a compact global tensor outside loops. "
          << "Otherwise pass a preallocated tensor";
      buffers.emplace(op->var.get(), Buffer{static_cast<int>(buffers.size()), false, {}});
      return Visit(op->value);
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<VisitInterrupt> Visit_(const VarObj* var) final {
    TVM_FFI_CHECK(!buffers.count(var), ValueError)
        << "Standalone CUDA workspace can only be passed directly to a kernel. "
        << "For other uses pass a preallocated tensor";
    return StmtExprVisitor::Visit_(var);
  }

  ffi::Optional<VisitInterrupt> Visit_(const CallObj* call) final {
    if (buffers.empty()) return StmtExprVisitor::Visit_(call);
    if (call->op.same_as(call_extern_op()) && !call->args.empty()) {
      auto* name = call->args[0].as<StringImmObj>();
      TVM_FFI_CHECK(!name || (name->value != "cudaSetDevice" && name->value != "cuCtxSetCurrent"),
                    ValueError)
          << "Cannot switch CUDA devices with live workspace";
    }
    if (!call->op.same_as(call_ffi_kernel_op())) {
      return StmtExprVisitor::Visit_(call);
    }
    const auto* attrs = call->attrs.as<CallFFIKernelAttr>();
    TVM_FFI_CHECK(attrs, ValueError) << "Expected CUDA launch metadata";
    tvm_cuda_launch::PackedLaunchPlan plan(attrs->launch_fields, attrs->launch_params,
                                           attrs->kernel_attrs);
    size_t split = plan.LaunchBegin(call->args.size(), attrs->num_kernel_args);
    ffi::Optional<Expr> stream;
    for (const auto& op : plan.operands) {
      if (op.field == tvm_cuda_launch::Field::kStream) {
        TVM_FFI_CHECK(op.index >= 0, ValueError) << "Expected a CUDA stream operand";
        stream = call->args[split + op.index];
      }
    }
    for (size_t i = 0; i < call->args.size(); ++i) {
      const auto& arg = call->args[i];
      auto* ptr = arg.as<CallObj>();
      if (i > 0 && i < split && ptr && ptr->op.same_as(tensor_data_ptr_op())) {
        auto it = buffers.find(ptr->args[0].as<VarObj>());
        if (it != buffers.end()) {
          Buffer& buf = it->second;
          TVM_FFI_CHECK(!stream || stream.value().as<VarObj>() || IsNullStream(*stream), ValueError)
              << "Bind the CUDA stream to a handle before allocating workspace";
          TVM_FFI_CHECK(!buf.used || (buf.stream.has_value() == stream.has_value() &&
                                      (!stream || stream.value().same_as(buf.stream.value()) ||
                                       (IsNullStream(*stream) && IsNullStream(*buf.stream)))),
                        ValueError)
              << "Standalone CUDA workspace requires a single stream per temporary tensor";
          buf.used = true;
          buf.stream = stream;
          continue;
        }
      }
      Visit(arg);
    }
    return std::nullopt;
  }
};

// The inner function publishes a pointer only after cudaMallocAsync succeeds.
// Its caller owns the zero-initialized slots, including on implicit exits from
// assertions, packed callbacks, library initialization or checked CUDA calls.
Stmt AllocateTemporary(const TensorVar& tensor, const WorkspacePlan::Buffer& buffer,
                       const TensorVar& slots) {
  Stmts stmts;
  PrimExpr bytes = IntImm::Int64(tensor.dtype().StorageBytes());
  for (const PrimExpr& extent : tensor.shape()) {
    PrimVar size("extent", PrimType::Int(64));
    stmts.push_back(Bind(size, prim::cast(extent, size.ty())));
    Require(&stmts, size > 0, "CUDA workspace extents must be positive");
    Require(&stmts, size <= truncdiv(IntImm::Int64(INT64_MAX), bytes),
            "CUDA workspace exceeds addressable memory");
    bytes = bytes * size;
  }
  Var stream("workspace_stream", PtrType::VoidPtrType());
  if (buffer.stream) {
    stmts.push_back(Bind(stream, Handle(*buffer.stream)));
  } else {
    auto device = Stack(&stmts, "device", PrimType::Int(32));
    CheckedCall(&stmts, API::kRuntime, "cudaGetDevice", {Handle(device.data())});
    stmts.push_back(
        Bind(stream, External(stream->ty, "tvm/ffi/extra/c_env_api.h", "TVMFFIEnvGetStream",
                              {IntImm::Int32(kDLCUDA), TensorLoad(device, {0})})));
  }
  auto data = Stack(&stmts, "allocation", PrimType::UInt(64));
  CheckedCall(&stmts, API::kRuntime, "cudaMallocAsync", {Handle(data.data()), bytes, stream});
  int index = 2 * buffer.slot;
  auto ptr = TensorLoad(data, {0});
  stmts.push_back(TensorStore(slots, {index}, ptr));
  stmts.push_back(TensorStore(slots, {index + 1}, Word(stream)));
  stmts.push_back(
      Bind(tensor, Call(tensor.ty(), decl_tensor_op(),
                        {tirx::reinterpret(tensor.ty()->DataPtrType(), ptr)}, {}, {tensor.ty()})));
  return SeqStmt(stmts);
}

Function WithCleanup(Function func, GlobalVar inner, int count) {
  Stmts stmts;
  // The worker can return an owned value before cudaFreeAsync fails. Keep it in
  // the wrapper's managed frame so either error path releases it.
  Var pending("pending_result", PtrType::VoidPtrType());
  stmts.push_back(Bind(pending, Call(pending->ty, alloc_any_frame_op(), {IntImm::Int64(1)})));
  auto slots = Stack(&stmts, "allocations", PrimType::UInt(64), count * 2);
  for (int i = 0; i < count; ++i) {
    stmts.push_back(TensorStore(slots, {2 * i}, IntImm(PrimType::UInt(64), 0)));
  }
  Args args(func->params.begin(), func->params.end());
  args.Set(3, pending);
  args.push_back(slots.data());
  PrimVar worker_status("worker_status", PrimType::Int(32));
  stmts.push_back(Bind(worker_status, Call(worker_status.ty(), inner, args)));
  // Release every successful allocation. Never replace the body's primary error.
  auto error = Stack(&stmts, "release_error", PrimType::Int(32));
  stmts.push_back(TensorStore(error, {0}, IntImm::Int32(0)));
  for (int i = count - 1; i >= 0; --i) {
    auto ptr = TensorLoad(slots, {2 * i});
    auto stream = TensorLoad(slots, {2 * i + 1});
    PrimVar status("free_status", PrimType::Int(32));
    Stmts release{Bind(status, External(status.ty(), "cuda_runtime_api.h", "cudaFreeAsync",
                                        {Handle(ptr), Handle(stream)})),
                  If(TensorLoad(error, {0}) == 0, TensorStore(error, {0}, status))};
    stmts.push_back(If(ptr != 0, SeqStmt(release)));
  }
  stmts.push_back(If(worker_status != 0, Fail()));
  CheckStatus(&stmts, API::kRuntime, "cudaFreeAsync", TensorLoad(error, {0}));
  // Transfer the entire tagged result to the caller after the last fallible operation.
  auto field = IntImm::Int32(kTVMFFIAnyValue);
  auto value = Call(AnyType(), abi_field_get_op(), {pending, IntImm::Int32(0), field});
  stmts.push_back(Evaluate(Call(PrimType::Int(32), abi_field_set_op(),
                                {func->params[3], IntImm::Int32(0), field, value})));
  stmts.push_back(Return(IntImm::Int32(0)));
  return RenewDef(Function(func->params, SeqStmt(stmts), func->ret_type, func->attrs, func->loc));
}

class HostLowerer : public StmtExprMutator {
 public:
  HostLowerer(Libraries* libraries, ffi::Optional<Function> launch)
      : libraries_(libraries), launch_(launch) {}

  Function Apply(Function func, IRModuleObj* mod) {
    launches_ = 0;
    workspace_ = ffi::make_object<WorkspacePlan>();
    workspace_->Visit(func->body);
    int count = static_cast<int>(workspace_->buffers.size());
    slots_ = std::nullopt;
    Stmts prefix;
    Var storage("workspace", PtrType(PrimType::UInt(64)));
    if (count) {
      TVM_FFI_CHECK(func->GetAttr(tvm::attr::kGlobalSymbol) &&
                        func->GetAttr(tvm::attr::kCallingConv) == CallingConv::kCPackedFunc &&
                        func->params.size() == 4 &&
                        func->ret_type.as_or_throw<PrimType>() == PrimType::Int(32),
                    ValueError)
          << "Standalone CUDA workspace requires a packed entry";
      slots_ = View(&prefix, "slots", PrimType::UInt(64), count * 2, storage);
    }
    auto body = Mutate(func->body, InplaceMode::kDisallow).ValueOrUnchanged(func->body);
    if (launches_ > 1) body = SeqStmt(tirx::MakeStmtUnique(body));
    if (count) {
      prefix.push_back(body);
      auto params = func->params;
      params.push_back(storage);
      auto target = func->GetAttr(tvm::attr::kTarget).value();
      Function worker(params, SeqStmt(prefix), func->ret_type,
                      DictAttrs({{tvm::attr::kTarget.name, target}}));
      TVM_FFI_CHECK(UndefinedVars(worker->body, worker->params).empty(), ValueError)
          << "Workspace stream must be available at the allocation site";
      GlobalVar inner(libraries_->names->FreshName("__tirx_with_workspace"));
      mod->Add(inner, RenewDef(worker));
      return WithCleanup(func, inner, count);
    }
    func.CopyOnWrite()->body = body;
    return func;
  }

 private:
  bool IsLaunch(const CallObj* call) const {
    if (!launch_ || !call->op.same_as(call_ffi_kernel_op())) return false;
    if (IsConfiguredKernelCall(call)) return true;
    const auto* name = call->args.empty() ? nullptr : call->args[0].as<StringImmObj>();
    return name && libraries_->generated.count(name->value);
  }

  UnchangedOr<Stmt> Mutate_(const EvaluateObj* stmt, InplaceMode mode) final {
    const auto* call = stmt->value.as<CallObj>();
    bool launch = call && IsLaunch(call);
    if (!call || (!launch && !IsChecked(call))) {
      return StmtExprMutator::Mutate_(stmt, mode);
    }
    // The outer statement is legal. Its operands still have to be expressions.
    (void)Mutate(call->args, mode);
    if (launch) {
      ++launches_;
      Stmt expanded = LowerLaunch(call, libraries_, launch_.value());
      // Reuse the same checked-call lowering as for user code and the loader.
      return Mutate(expanded, InplaceMode::kDisallow).ValueOrUnchanged(expanded);
    }
    auto api = call->attrs.as<DictAttrsObj>()->dict.at("cuda_check").cast<ffi::String>();
    TVM_FFI_CHECK(api == "runtime" || api == "driver", ValueError) << "Unknown CUDA API " << api;
    TVM_FFI_CHECK(!call->args.empty() && call->args[0].as<StringImmObj>(), ValueError)
        << "A checked CUDA call requires a C function name";
    Stmts stmts;
    CheckedCall(&stmts, api == "driver" ? API::kDriver : API::kRuntime,
                call->args[0].as_or_throw<StringImm>()->value,
                Args(call->args.begin() + 1, call->args.end()));
    return SeqStmt(stmts, stmt->loc);
  }

  UnchangedOr<Stmt> Mutate_(const BindObj* stmt, InplaceMode mode) final {
    if (auto it = workspace_->buffers.find(stmt->var.get()); it != workspace_->buffers.end()) {
      return AllocateTemporary(stmt->var.as_or_throw<TensorVar>(), it->second, slots_.value());
    }
    // MakePackedAPI already uses this status for its early return. Set the FFI
    // error first to avoid propagating a stale message on a bad device.
    auto* call = stmt->value.as<CallObj>();
    if (call && call->op.same_as(call_extern_op()) && call->args.size() == 3 &&
        call->args[0].as_or_throw<StringImm>()->value == "TVMBackendSetDevice" &&
        call->args[1].as<IntImmObj>() &&
        call->args[1].as<IntImmObj>()->value.as<int>().value() == kDLCUDA) {
      Stmts stmts;
      CheckedCall(&stmts, API::kRuntime, "cudaSetDevice", {call->args[2]},
                  stmt->var.as_or_throw<PrimVar>());
      return SeqStmt(stmts, stmt->loc);
    }
    return StmtExprMutator::Mutate_(stmt, mode);
  }

  UnchangedOr<Expr> Mutate_(const CallObj* call, InplaceMode mode) final {
    TVM_FFI_CHECK(!IsLaunch(call) && !IsChecked(call), ValueError)
        << "A direct CUDA launch or checked call must be used as a statement";
    // LowerTVMBuiltin would introduce workspace callbacks that a TVM-FFI-only
    // process cannot initialize. The launcher's own stack storage is independent.
    static const Op alloc_workspace = Op::Get("tirx.alloc_workspace");
    static const Op free_workspace = Op::Get("tirx.free_workspace");
    TVM_FFI_CHECK(!call->op.same_as(alloc_tensor_op()) && !call->op.same_as(alloc_workspace) &&
                      !call->op.same_as(free_workspace),
                  ValueError)
        << "Direct CUDA host objects cannot allocate TIRx workspace. "
        << "Pass a preallocated tensor as a function argument instead of using T.alloc_tensor";
    return StmtExprMutator::Mutate_(call, mode);
  }

  ffi::ObjectPtr<WorkspacePlan> workspace_;
  ffi::Optional<TensorVar> slots_;
  size_t launches_ = 0;
  Libraries* libraries_;
  ffi::Optional<Function> launch_;
};

Pass LowerCUDAHostLaunch(Cubins images, ffi::Optional<KernelImages> generated,
                         ffi::Optional<Function> load, ffi::Optional<Function> unload,
                         ffi::Optional<Function> launch) {
  bool has_images = !images.empty();
  TVM_FFI_CHECK(load.has_value() == has_images && unload.has_value() == has_images &&
                    launch.has_value() == has_images,
                ValueError)
      << "Provide all three CUDA templates with cubins or omit them together";
  if (launch) {
    TVM_FFI_CHECK(load.value()->params.size() == 2 && unload.value()->params.size() == 1,
                  ValueError)
        << "Expected CUDA callbacks load(out, image) and unload(key)";
  }
  auto transform = [images, generated, load, unload, launch](IRModule mod,
                                                             tvm::transform::PassContext) {
    UniqueNameSupply names(mod->functions.begin(), mod->functions.end(),
                           [](const auto& kv) { return kv.first->name_hint; });
    if (!generated && !images.empty()) mod = BindCUDAHostCalls(mod, images, false);
    Libraries libraries{generated.value_or(KernelImages{}), names, {}};
    auto lower = ffi::make_object<HostLowerer>(&libraries, launch);
    ffi::Optional<Target> target;
    auto funcs = mod->functions;
    auto* result = mod.CopyOnWrite();
    for (const auto& [gv, func] : funcs) {
      auto f = func.as_or_throw<Function>();
      if (!target) target = f->GetAttr(tvm::attr::kTarget);
      result->Update(gv, lower->Apply(f, result));
    }
    for (const auto& [symbol, init] : libraries.used) {
      TVM_FFI_CHECK(target.has_value(), ValueError) << "Expected a bound host target";
      auto attach = [&](Function f) {
        return WithAttrs(f, {{tvm::attr::kTarget.name, target.value()}});
      };
      auto image = GenericConst(PtrType::VoidPtrType(), images.at(symbol));
      result->Add(init,
                  attach(lower->Apply(tirx::BindTrailingParams(load.value(), {image}), result)));
      // The private loader name keys the same static handle in the launch template.
      auto dtor = tirx::BindTrailingParams(unload.value(), {StringImm(init->name_hint)});
      result->Add(GlobalVar(names->FreshName("__tirx_unload_library")), attach(dtor));
    }
    return mod;
  };
  return tvm::transform::CreateModulePass(transform, 0, "cuda.LowerCUDAHostLaunch");
}
}  // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  ffi::reflection::GlobalDef()
      .def("tirx.backend.cuda.transform.BindCUDAHostCalls", BindCUDAHostCalls)
      .def("tirx.backend.cuda.transform.HasCheckedCalls", HasCheckedCalls)
      .def("tirx.backend.cuda.transform.LowerCUDAHostLaunch", LowerCUDAHostLaunch);
}

}  // namespace tvm::tirx::transform
