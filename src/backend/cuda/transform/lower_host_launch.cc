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
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/unique_name_supply.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>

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

TensorLoad Load(TensorVar var) { return TensorLoad(var, {0}); }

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

void Require(Stmts* stmts, PrimExpr condition, const char* message) {
  stmts->push_back(AssertStmt(condition, StringImm("ValueError"), {StringImm(message)}));
}

// Attribute values follow the CUDA driver ABI. Check against the SDK at build time.
void SetSharedMemory(Stmts* stmts, Expr function, PrimExpr device, PrimExpr shared) {
  Stmts body;
  auto bytes = Stack(&body, "static_bytes", PrimType::Int(32));
  auto limit = Stack(&body, "default_limit", PrimType::Int(32));
  CheckedCall(&body, API::kDriver, "cuFuncGetAttribute",
              {Handle(bytes.data()), IntImm::Int32(1), function});
  CheckedCall(&body, API::kDriver, "cuDeviceGetAttribute",
              {Handle(limit.data()), IntImm::Int32(8), device});
  auto total = shared + prim::cast(Load(bytes), PrimType::Int(64));
  Stmts opt;
  auto maximum = Stack(&opt, "optin_limit", PrimType::Int(32));
  CheckedCall(&opt, API::kDriver, "cuDeviceGetAttribute",
              {Handle(maximum.data()), IntImm::Int32(97), device});
  Require(&opt, total <= prim::cast(Load(maximum), PrimType::Int(64)),
          "Requested shared memory exceeds the CUDA device limit");
  // Concurrent launches on the same device must always set the same limit.
  CheckedCall(&opt, API::kDriver, "cuFuncSetAttribute",
              {function, IntImm::Int32(8), Load(maximum) - Load(bytes)});
  body.push_back(If(total > prim::cast(Load(limit), PrimType::Int(64)), SeqStmt(opt)));
  stmts->push_back(If(shared > 0, SeqStmt(body)));
}

PrimExpr Argument(Expr arg) {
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
  TVM_FFI_THROW(ValueError) << "Unsupported direct CUDA kernel argument type: " << arg->ty;
}

Expr Parameters(Stmts* stmts, const Args& args, int count) {
  if (!count) return ConstHandle(0);
  auto pointers = Stack(stmts, "parameters", PrimType::UInt(64), count);
  for (int i = 0; i < count; ++i) {
    PrimExpr value = Argument(args[1 + i]);
    auto slot = Stack(stmts, "arg", value.ty());
    stmts->push_back(TensorStore(slot, {0}, value));
    stmts->push_back(TensorStore(pointers, {i}, Word(slot.data())));
  }
  return Handle(pointers.data());
}

PrimExpr Dimension(Stmts* stmts, const std::string& name, Expr expr, bool shared = false) {
  PrimVar value(name, PrimType::Int(64));
  stmts->push_back(Bind(value, prim::cast(expr.as_or_throw<PrimExpr>(), value.ty())));
  const char* error = shared ? "Invalid shared memory size" : "Invalid CUDA launch dimension";
  Require(stmts, value >= (shared ? 0 : 1), error);
  Require(stmts, value <= IntImm::Int64(UINT32_MAX), error);
  return value;
}

// Linux LP64 CUlaunchConfig. The first seven fields are 32-bit words,
// followed by padding, stream, attributes and a zero attribute count.
Expr LaunchConfig(Stmts* stmts, const ffi::Array<PrimExpr>& dims, Expr stream) {
  auto config = Stack(stmts, "config", PrimType::UInt(64), 7);
  auto words = View(stmts, "dimensions", PrimType::UInt(32), 8, Handle(config.data()));
  for (int i = 0; i < 7; ++i) {
    stmts->push_back(TensorStore(words, {i}, prim::cast(dims[i], PrimType::UInt(32))));
  }
  stmts->push_back(TensorStore(config, {4}, Word(stream)));
  for (int i : {5, 6}) stmts->push_back(TensorStore(config, {i}, IntImm(PrimType::UInt(64), 0)));
  return Handle(config.data());
}

Expr GetLibrary(Stmts* stmts, GlobalVar init) {
  Var slot("library_slot", PtrType::VoidPtrType());
  stmts->push_back(Bind(slot, Call(slot->ty, static_handle_op(), {StringImm(init->name_hint)})));
  Expr callback = Call(PtrType::VoidPtrType(), address_of_op(), {init});
  auto status =
      External(PrimType::Int(32), "tvm/ffi/c_api.h", "TVMFFIHandleInitOnce", {slot, callback});
  stmts->push_back(If(status.as_or_throw<PrimExpr>() != 0, Fail()));
  auto library = View(stmts, "library", PrimType::UInt(64), 1, slot);
  return Handle(Load(library));
}

using Cubins = ffi::Map<ffi::String, ffi::Bytes>;

// Resolve the image at compile time. Only the unqualified entry name reaches CUDA.
struct Libraries {
  Cubins images;
  UniqueNameSupply names;
  std::map<std::string, GlobalVar> used;

  std::pair<GlobalVar, StringImm> Resolve(std::string name) {
    auto dot = name.find('.');
    std::string symbol;
    if (dot == std::string::npos) {
      TVM_FFI_CHECK(images.size() == 1, ValueError)
          << "Ambiguous CUDA kernel " << name << ". Use 'cubin." << name
          << "' to select an image from cuda.cubin";
      symbol = (*images.begin()).first;
    } else {
      symbol = name.substr(0, dot);
      TVM_FFI_CHECK(!symbol.empty() && images.count(symbol), ValueError)
          << "Unknown cubin symbol '" << symbol << "' for CUDA kernel " << name
          << ". Declare it in cuda.cubin";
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

Stmt LowerLaunch(const CallObj* call, Libraries* libraries) {
  auto* attrs = call->attrs.as<CallFFIKernelAttr>();
  const auto& args = call->args;
  TVM_FFI_CHECK(attrs && attrs->num_kernel_args >= 0 && !args.empty() &&
                    args[0].as<StringImmObj>() && attrs->num_kernel_args <= INT32_MAX &&
                    1 + attrs->num_kernel_args + attrs->launch_fields.size() == args.size(),
                ValueError)
      << "Direct host compilation requires a named kernel with a CUDA LaunchConfig";
  TVM_FFI_CHECK(attrs->kernel_attrs.empty(), ValueError)
      << "Direct CUDA host objects do not yet support kernel attributes";
  auto [init, entry] = libraries->Resolve(args[0].as<StringImmObj>()->value);
  std::unordered_map<std::string, Expr> fields;
  size_t split = 1 + attrs->num_kernel_args;
  for (size_t i = 0; i < attrs->launch_fields.size(); ++i) {
    TVM_FFI_CHECK(fields.emplace(attrs->launch_fields[i], args[split + i]).second, ValueError)
        << "Duplicate CUDA launch field " << attrs->launch_fields[i];
  }
  Stmts stmts;
  auto dimensions = [&](const std::string& group) {
    ffi::Array<PrimExpr> values;
    for (char axis : {'x', 'y', 'z'}) {
      std::string key = group + "." + axis;
      TVM_FFI_CHECK(fields.count(key), ValueError) << "Missing CUDA launch dimension " << key;
      values.push_back(Dimension(&stmts, group + "_" + axis, fields.at(key)));
      fields.erase(key);
    }
    return values;
  };
  // A grid expression such as ceildiv(n, threads) can divide by a block extent.
  // Bound each factor before multiplying, then restore CUlaunchConfig field order.
  auto block = dimensions("block");
  const char* limit = "CUDA block must contain at most 1024 threads";
  for (const auto& extent : block) Require(&stmts, extent <= 1024, limit);
  Require(&stmts, block[0] * block[1] * block[2] <= 1024, limit);
  auto dims = dimensions("grid");
  dims.insert(dims.end(), block.begin(), block.end());
  bool dynamic = fields.count("dynamic_smem_bytes");
  PrimExpr shared = dynamic ? Dimension(&stmts, "shared", fields.at("dynamic_smem_bytes"), true)
                            : PrimExpr(IntImm::Int64(0));
  dims.push_back(shared);
  fields.erase("dynamic_smem_bytes");
  Expr params = Parameters(&stmts, args, attrs->num_kernel_args);
  auto device = Stack(&stmts, "device", PrimType::Int(32));
  CheckedCall(&stmts, API::kRuntime, "cudaGetDevice", {Handle(device.data())});
  Expr library = GetLibrary(&stmts, init);
  auto kernel = Stack(&stmts, "kernel", PrimType::UInt(64));
  CheckedCall(&stmts, API::kDriver, "cuLibraryGetKernel", {Handle(kernel.data()), library, entry});
  auto function = Stack(&stmts, "function", PrimType::UInt(64));
  CheckedCall(&stmts, API::kDriver, "cuKernelGetFunction",
              {Handle(function.data()), Handle(Load(kernel))});
  Expr fn = Handle(Load(function));
  if (dynamic) SetSharedMemory(&stmts, fn, Load(device), shared);
  Expr stream = fields.count("stream")
                    ? fields.at("stream")
                    : Expr(External(PtrType::VoidPtrType(), "tvm/ffi/extra/c_env_api.h",
                                    "TVMFFIEnvGetStream", {IntImm::Int32(kDLCUDA), Load(device)}));
  fields.erase("stream");
  if (!fields.empty()) {
    TVM_FFI_THROW(ValueError) << "Unsupported direct CUDA launch attributes: "
                              << fields.begin()->first;
  }
  Expr config = LaunchConfig(&stmts, dims, stream);
  CheckedCall(&stmts, API::kDriver, "cuLaunchKernelEx", {config, fn, params, ConstHandle(0)});
  return SeqStmt(stmts, call->loc);
}

bool IsChecked(const CallObj* call) {
  const auto* attrs = call->attrs.as<DictAttrsObj>();
  return call->op.same_as(call_extern_op()) && attrs && attrs->dict.count("cuda_check");
}

class HostLowerer : public StmtExprMutator {
 public:
  explicit HostLowerer(Libraries* libraries) : libraries_(libraries) {}

  Function Apply(Function func) {
    auto body = Mutate(func->body, InplaceMode::kDisallow).ValueOrUnchanged(func->body);
    func.CopyOnWrite()->body = body;
    return func;
  }

 private:
  UnchangedOr<Stmt> Mutate_(const EvaluateObj* stmt, InplaceMode mode) final {
    const auto* call = stmt->value.as<CallObj>();
    if (!call || (!call->op.same_as(call_ffi_kernel_op()) && !IsChecked(call))) {
      return StmtExprMutator::Mutate_(stmt, mode);
    }
    // The outer statement is legal. Its operands still have to be expressions.
    (void)Mutate(call->args, mode);
    if (call->op.same_as(call_ffi_kernel_op())) {
      return LowerLaunch(call, libraries_);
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
    TVM_FFI_CHECK(!call->op.same_as(call_ffi_kernel_op()) && !IsChecked(call), ValueError)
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

  Libraries* libraries_;
};

// Bind the final template parameter and keep the native callback signature.
Function BindCallback(Function callback, Expr value) {
  auto fresh = tirx::RenewDef(callback);
  auto subst = ffi::make_object<StmtExprMutator>();
  auto params = fresh->params;
  subst->VarRemapSet(params.back(), value);
  params.pop_back();
  auto body = subst->Mutate(fresh->body).ValueOrUnchanged(fresh->body);
  return Function(params, body, fresh->ret_type, fresh->attrs);
}

Pass LowerCUDAHostLaunch(Cubins images, Function load, Function unload) {
  TVM_FFI_CHECK(load->params.size() == 2 && unload->params.size() == 1, ValueError)
      << "Expected CUDA callbacks load(out, image) and unload(key)";
  auto transform = [images, load, unload](IRModule mod, tvm::transform::PassContext) {
    UniqueNameSupply names(mod->functions.begin(), mod->functions.end(),
                           [](const auto& kv) { return kv.first->name_hint; });
    Libraries libraries{images, names, {}};
    auto lower = ffi::make_object<HostLowerer>(&libraries);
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
      result->Add(init, attach(lower->Apply(BindCallback(load, image))));
      // The private loader name keys the same static handle in GetLibrary.
      auto dtor = BindCallback(unload, StringImm(init->name_hint));
      result->Add(GlobalVar(names->FreshName("__tirx_unload_library")), attach(dtor));
    }
    return mod;
  };
  return tvm::transform::CreateModulePass(transform, 0, "cuda.LowerCUDAHostLaunch");
}
}  // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  ffi::reflection::GlobalDef().def("tirx.backend.cuda.transform.LowerCUDAHostLaunch",
                                   LowerCUDAHostLaunch);
}

}  // namespace tvm::tirx::transform
