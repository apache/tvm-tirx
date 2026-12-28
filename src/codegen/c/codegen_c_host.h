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
 * \file codegen_c_host.h
 * \brief Generate C host code.
 */
#ifndef TVM_CODEGEN_C_CODEGEN_C_HOST_H_
#define TVM_CODEGEN_C_CODEGEN_C_HOST_H_

#include <tvm/ir/prim/expr.h>

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "codegen_c.h"
#include "tvm/codegen/codegen.h"

namespace tvm {
namespace codegen {

class CodeGenCHost : public CodeGenC {
 public:
  CodeGenCHost();
  void Init(bool output_ssa, bool emit_asserts, bool emit_fwd_func_decl, std::string target_str);

  void InitGlobalContext();

  void AddFunction(const GlobalVar& gvar, const Function& f) override;
  void AddFunction(const GlobalVar& gvar, const Function& f, bool emit_fwd_func_decl);
  /*!
   * \brief Add functions from the (unordered) range to the current module in a deterministic
   * order. This helps with debugging.
   *
   * \param functions A vector of unordered range of current module.
   */
  void AddFunctionsOrdered(std::vector<std::pair<tvm::GlobalVar, tvm::BaseFunc>> functions);
  void DefineModuleName();

  using CodeGenC::PrintType;
  void PrintType(const PrimType& t, std::ostream& os) override;  // NOLINT(*)
  void PrintFuncPrefix(std::ostream& os) final;                  // NOLINT(*)

  using CodeGenC::Dispatch;
  void PrintType(const Type& type, std::ostream& os) override;

  // overload visitor functions
  void Dispatch_(const prim::BroadcastObj* op, std::ostream& os) final;  // NOLINT(*)
  void Dispatch_(const GenericConstObj* op, std::ostream& os) final;
  void PrintFunctionSignature(const ffi::String& name, const Function& func,
                              std::ostream& os) override;
  void Dispatch_(const CallObj* op, std::ostream& os) override;   // NOLINT(*)
  void Dispatch_(const FloatImmObj* op, std::ostream& os) final;  // NOLINT(*)
  // overload min and max to use the ternary operator, so we don't rely on the
  // standard library implementations
  void Dispatch_(const prim::MinObj* op, std::ostream& os) final;  // NOLINT(*)
  void Dispatch_(const prim::MaxObj* op, std::ostream& os) final;  // NOLINT(*)

  void Dispatch_(const AssertStmtObj* op) final;  // NOLINT(*)

  void GenerateForwardFunctionDeclarations(ffi::String global_symbol,
                                           const ffi::Array<Type>& arg_types,
                                           const Type& ret_type) override;
  ffi::Array<ffi::String> GetFunctionNames() { return function_names_; }

 protected:
  void EmitFrameCleanup(const std::string& scratch_result = {});
  void DeclareFrameCleanup();
  void InitFuncState(const Function& func) final;
  // Plain C has no address-space qualifiers.  Buffer storage scopes still
  // control allocation lowering, but are not part of emitted pointer types.
  bool IsScopePartOfType() const final { return false; }

 private:
  std::string object_frame_ = "NULL", any_frame_ = "NULL";
  int64_t object_frame_count_ = 0, any_frame_count_ = 0;
  bool managed_cleanup_declared_ = false;
  bool has_dtor_marker_ = false;
  void CheckRuntimeStatus(const std::string& call, const std::string& scratch_result = {});
  void EmitAllocObjectFrame(const CallObj* op, std::ostream& os);
  void EmitAllocAnyFrame(const CallObj* op, std::ostream& os);
  void EmitRetainAnySlot(const CallObj* op, std::ostream& os);
  void EmitDropObjectSlot(const CallObj* op, std::ostream& os);
  void EmitDropAnySlot(const CallObj* op, std::ostream& os);
  std::string EmitClearSlot(const CallObj* op, const char* type, const char* empty);
  void EmitConditionalDecRef(const std::string& object, const std::string& condition);
  std::string EmitFrameArray(const char* name, const char* type, const char* empty, int64_t count);

  std::string FreshGlobal(const std::string& hint);
  std::unordered_map<std::string, std::string> static_handles_;
  std::unordered_map<const GenericConstObj*, std::string> byte_constants_;
  std::string module_name_;
  struct PackedGlobalNames {
    std::string handle;
    std::string initializer;
  };
  std::unordered_map<std::string, PackedGlobalNames> packed_globals_;
  // Cached type table entries of the object classes tested by is_object_instance.
  std::unordered_map<std::string, PackedGlobalNames> object_types_;
  /* \brief names of the functions declared in this module */
  ffi::Array<ffi::String> function_names_;
  /*! \brief whether to emit asserts in the resulting C code */
  bool emit_asserts_;
  /*! \brief whether to emit forwared function declarations in the resulting C code */
  bool emit_fwd_func_decl_;
  /*! \brief whether to generate the entry function if encountered */
  bool has_main_func_ = false;

  std::string PrintGetFuncFromBackend(const std::string& func_name);
  void PrintCallPacked(const CallObj* op, std::ostream& os);
  void PrintIsObjectInstance(const CallObj* op, std::ostream& os);
  /*!
   * \brief Print min/max, propagating floating-point NaNs and selecting rhs on ties.
   * Forces the operands to be in SSA form.
   * \param lhs Left operand.
   * \param rhs Right operand.
   * \param is_min Whether to print min (true) or max (false).
   * \param os stream reference to print into
   */
  void PrintMinMax(const PrimExpr& lhs, const PrimExpr& rhs, bool is_min,
                   std::ostream& os);  // NOLINT(*)
};

}  // namespace codegen
}  // namespace tvm

#endif  // TVM_CODEGEN_C_CODEGEN_C_HOST_H_
