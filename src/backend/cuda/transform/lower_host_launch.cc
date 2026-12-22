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
void CheckedCall(Stmts* stmts, API api, ffi::String name, const Args& args,
                 PrimVar status = PrimVar("status", PrimType::Int(32))) {
  const char* header = api == API::kDriver ? "cuda.h" : "cuda_runtime_api.h";
  stmts->push_back(Bind(status, External(status.ty(), header, name, args)));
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

class HostLowerer : public StmtExprMutator {
 public:
  HostLowerer(Libraries* libraries, ffi::Optional<Function> launch)
      : libraries_(libraries), launch_(launch) {}

  Function Apply(Function func) {
    launches_ = 0;
    auto body = Mutate(func->body, InplaceMode::kDisallow).ValueOrUnchanged(func->body);
    // Constant branches in a renewed template (e.g. throw_last_error)
    // can still share statement identity between two expansions.
    if (launches_ > 1) body = SeqStmt(tirx::MakeStmtUnique(body));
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
      result->Update(gv, lower->Apply(f));
    }
    for (const auto& [symbol, init] : libraries.used) {
      TVM_FFI_CHECK(target.has_value(), ValueError) << "Expected a bound host target";
      auto attach = [&](Function f) {
        return WithAttrs(f, {{tvm::attr::kTarget.name, target.value()}});
      };
      auto image = GenericConst(PtrType::VoidPtrType(), images.at(symbol));
      result->Add(init, attach(lower->Apply(tirx::BindTrailingParams(load.value(), {image}))));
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
