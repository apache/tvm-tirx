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
 * \file codegen_opencl.h
 * \brief Generate OpenCL device code.
 */
#ifndef TVM_TARGET_OPENCL_CODEGEN_OPENCL_H_
#define TVM_TARGET_OPENCL_CODEGEN_OPENCL_H_

#include <tvm/codegen/codegen.h>
#include <tvm/runtime/memory_scope.h>

#include <cstdint>
#include <string>
#include <unordered_map>

#include "../../../codegen/c/codegen_c.h"

namespace tvm {
namespace codegen {

class CodeGenOpenCL final : public CodeGenC {
 public:
  explicit CodeGenOpenCL(Target target);
  std::string Finish();

  // override print thread tag.
  void DeclareFunction(const GlobalVar& gvar, const Function& func) final;
  void AddFunction(const GlobalVar& gvar, const Function& func) final;
  void InitFuncState(const Function& f) final;
  void PrintFuncPrefix(std::ostream& os) final;  // NOLINT(*)
  void PrintExtraAttrs(const Function& f, std::ostream& os) final;
  void PreFunctionBody(const Function& f) final;                                  // NOLINT(*)
  void BindThreadIndex(const PrimVar& var, const ffi::String& thread_tag) final;  // NOLINT(*)
  void PrintStorageQualifier(const VarObj* var, std::ostream& os) final;
  void PrintStorageScope(const runtime::MemoryScope& scope, std::ostream& os) final;  // NOLINT(*)
  void PrintStorageSync(const CallObj* op) final;                                     // NOLINT(*)
  using CodeGenC::PrintType;
  void PrintType(const PrimType& t, std::ostream& os) final;  // NOLINT(*)
  void PrintType(const Type& type, std::ostream& os) final;   // NOLINT(*)
  std::string GetVecLoad(const PrimType& t, const VarObj* buffer, PrimExpr base) final;
  void PrintVecStore(const VarObj* buffer, const PrimType& t, PrimExpr base,
                     const std::string& value) final;  // NOLINT(*)
  void PrintVecElemLoadExpr(const PrimType& t, int i, const std::string& value,
                            std::ostream& os) final;  // NOLINT(*)
  // the address of load/store
  void PrintVecAddr(const VarObj* buffer, const PrimType& t, PrimExpr base,
                    std::ostream& os);                       // NOLINT(*)
  void PrintRestrict(const Var& v, std::ostream& os) final;  // NOLINT(*)
  std::string CastFromTo(std::string value, const PrimType& from,
                         const PrimType& target) final;                         // NOLINT(*)
  std::string CastTo(std::string value, const PrimType& target);                // NOLINT(*)
  void SetTextureScope(const std::unordered_map<const VarObj*, std::string>&);  // NOLINT(*)

  // overload visitor
  void Dispatch_(const BindObj* op) final;
  void DispatchAllocTensor(const BindObj* op, const CallObj* buffer_call);
  void Dispatch_(const prim::BroadcastObj* op, std::ostream& os) final;  // NOLINT(*)
  void Dispatch_(const prim::RampObj* op, std::ostream& os) final;       // NOLINT(*)
  void Dispatch_(const CallObj* op, std::ostream& os) final;             // NOLINT(*)
  void Dispatch_(const FloatImmObj* op, std::ostream& os) final;         // NOLINT(*)

  // overload min and max to avoid ambiguous call errors
  void Dispatch_(const prim::MinObj* op, std::ostream& os) final;
  void Dispatch_(const prim::MaxObj* op, std::ostream& os) final;
  void Dispatch_(const prim::AndObj* op, std::ostream& os) final;
  void Dispatch_(const prim::OrObj* op, std::ostream& os) final;
  void Dispatch_(const prim::SelectObj* op, std::ostream& os) final;
  void Dispatch_(const prim::ModObj* op, std::ostream& os) final;

 private:
  struct FragmentInfo {
    int m, n, k;
  };
  const VarObj* GetFragment(const Expr& expr);
  void CheckFragmentShape(const VarObj* fragment, const CallObj* call);
  void PrintFragment(const Expr& expr, const Expr& index, std::ostream& os);
  std::unordered_map<const VarObj*, FragmentInfo> fragments_;
  const bool supports_qcom_cooperative_matrix_;
  bool enable_qcom_cooperative_matrix_{false};
  std::unordered_map<const VarObj*, std::string> texture_access_qualifiers_;
  // whether enable fp16 and fp64 extension
  bool enable_fp16_{false};
  bool enable_fp64_{false};
  // Whether to enable atomics extension.
  bool enable_atomics_{false};
  // Whether to enable sampler or sampler-less texture reads,
  // where the choice depends on the OpenCL version used.
  bool enable_compliant_texture_reads_{false};
  // Mapping from buffer to allocation size.
  // Useful to track when a scalar store of a vectorized texture load is required.
  std::unordered_map<const ffi::Object*, size_t> allocation_size_;
};

}  // namespace codegen
}  // namespace tvm

#endif  // TVM_TARGET_OPENCL_CODEGEN_OPENCL_H_
