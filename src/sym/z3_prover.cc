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
 * \file src/sym/z3_prover.cc
 * \brief Optional Z3 SMT solver backend for sym::Analyzer.
 *
 * The real implementation is compiled only when TVM_USE_Z3 is defined (set by
 * the USE_Z3 CMake option). Otherwise a conservative stub is compiled so the
 * C++ and Python APIs stay available without a Z3 dependency.
 */
#ifdef TVM_USE_Z3

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/extra/structural_hash.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/expr_functor.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "constraint_helpers.h"
#include "tvm/ffi/cast.h"
#include "tvm/ffi/dtype.h"
#include "tvm/ffi/object.h"
#include "tvm/ffi/string.h"
#include "tvm/ir/expr.h"
#include "z3++.h"

namespace tvm::sym {
using namespace tvm::prim;

using namespace ffi;

namespace {

z3::expr IntegerValue(z3::context& ctx, const ffi::BigInt& value) {
  if (auto small = value.as<int64_t>(); small.has_value()) return ctx.int_val(*small);
  std::ostringstream os;
  os << value;
  return ctx.int_val(os.str().c_str());
}

struct Namespace {
  std::unordered_set<std::string> used_names;
  /// @brief Get a new name that is not used before
  /// This function is used to generate z3 variable names
  ///
  /// Z3 may deduplicate variables with the same name, which
  /// causes issues when different TVM variables are mapped to
  /// the same z3 variable.
  ///
  /// This function generates unique names by appending
  /// suffixes to the original expression string representation.
  ///
  /// such as : "x", "x$1", "x$2", ...
  std::string GetNewName(const PrimExpr& expr) {
    std::stringstream ss;
    ss << expr;
    auto name = ss.str();
    if (used_names.count(name) == 0) {
      used_names.insert(name);
      return name;
    }
    int idx = 1;
    std::string check_name = name + "$" + std::to_string(idx);
    while (used_names.count(check_name)) {
      idx++;
      check_name = name + "$" + std::to_string(idx);
    }
    used_names.insert(check_name);
    return check_name;
  }
};

}  // namespace

class Z3Prover::Impl final : tvm::ExprFunctor<z3::expr(const Expr&)> {
 public:
  using Base = tvm::ExprFunctor<z3::expr(const Expr&)>;
  using Self = Z3Prover::Impl;

  AnalyzerObj* analyzer;
  /// @brief Z3 context owning every handle of this prover.
  // Null until the solver materializes; Materialize creates a context private
  // to this prover. Clones copy the raw journal and materialize independently.
  std::shared_ptr<z3::context> ctx;

  /// @brief Z3 solver instance
  std::optional<z3::solver> solver;

  /// @brief Memoized PrimExpr -> slot in z3_pool_. Holds no Z3 handles, so
  /// its pointer-hashed bucket order cannot affect Z3 object lifetime.
  std::unordered_map<PrimExpr, size_t, StructuralHash, prim::ExprDeepEqual> memo_;

  /// @brief Slots owning the memoized Z3 handles, plus a free-slot stack.
  /// Handles are created and released only at fixed points of the execution
  /// path (never in hash-bucket order), so Z3's AST-ID recycling -- and thus
  /// solver behavior under rlimit -- stays deterministic across processes.
  std::vector<std::optional<z3::expr>> z3_pool_;
  std::vector<size_t> free_slots_;

  void MemoPut(const PrimExpr& expr, const z3::expr& z3_expr) {
    auto [it, inserted] = memo_.emplace(expr, 0);
    if (!inserted) return;
    if (free_slots_.empty()) {
      it->second = z3_pool_.size();
      z3_pool_.emplace_back(z3_expr);
    } else {
      it->second = free_slots_.back();
      free_slots_.pop_back();
      z3_pool_[it->second] = z3_expr;
    }
  }

  void MemoErase(const PrimExpr& expr) {
    auto it = memo_.find(expr);
    if (it == memo_.end()) return;
    z3_pool_[it->second].reset();
    free_slots_.push_back(it->second);
    memo_.erase(it);
  }

  const z3::expr* MemoGet(const PrimExpr& expr) const {
    auto it = memo_.find(expr);
    return it == memo_.end() ? nullptr : &*z3_pool_[it->second];
  }

  /// @brief Namespace for variable naming
  Namespace ns;

  /// @brief Timeout in milliseconds
  unsigned timeout_ms{UINT_MAX};

  /// @brief Max steps
  unsigned rlimit{UINT_MAX};

  /// @brief Create a z3 solver with custom options
  static z3::solver CreateSolver(z3::context& ctx) {
    z3::solver result(ctx);
    // here we disable model generation to speed up the solving process
    result.set("model", false);
    // ensure determinstic behavior
    result.set("random_seed", (unsigned)42);
    return result;
  }

  Impl(AnalyzerObj* parent) : analyzer(parent) {
    // The solver (and its context) is created lazily (see Materialize).
    // Analyzers are constructed in large numbers as cheap scratch objects,
    // and only a tiny fraction ever reaches the Z3 fallback of CanProve;
    // creating the solver (and translating every IngestBinding into Z3 constraints)
    // eagerly made every Analyzer pay Z3's initialization cost up front.
    // Until the first operation that actually needs the solver,
    // IngestBinding/AddPredicate only journal their arguments into scope_stack_.
    scope_stack_.push_back({});
    scope_side_effects_.push_back({});
    // use rlimit, not timeout to ensure deterministic behavior
    SetRLimit(10000U);
  }

  // Materialize only on a proving/debug query. The single root journal records
  // the accepted binding/predicate order; additive sync extends it and removal
  // replaces it. Temporary query predicates are supplied as check assumptions.
  void Materialize() {
    if (solver) return;
    // The solver gets its own context: verdicts under the deterministic
    // rlimit budget depend on the context's accumulated AST state (ids feed
    // the search heuristics), so sharing a context couples every solver's
    // borderline answers to whichever analyzers happened to materialize
    // before it. A private context makes each analyzer's answers a pure
    // function of its own journal and query history. Unmaterialized provers
    // hold no context (and no Z3 state) at all.
    ctx = std::make_shared<z3::context>();
    solver.emplace(CreateSolver(*ctx));
    if (timeout_ms != UINT_MAX) {
      solver->set("timeout", timeout_ms);
    }
    if (rlimit != UINT_MAX) {
      solver->set("rlimit", rlimit);
    }
    TVM_FFI_ICHECK_EQ(scope_side_effects_.size(), scope_stack_.size());
    for (size_t scope_index = 0; scope_index < scope_stack_.size(); ++scope_index) {
      for (const Scope& entry : scope_stack_[scope_index]) {
        switch (entry.kind) {
          case Scope::BindValue:
            ApplyBindValue(entry.var.value(), entry.value.value());
            break;
          case Scope::BindRange:
            ApplyBindRange(entry.var.value(), entry.begin.value(), entry.extent.value());
            break;
          case Scope::Constraint:
            ApplyConstraint(entry.constraint.value(), entry.is_assume, scope_index);
            break;
        }
      }
    }
  }

  /// @brief Create a Free z3 expression from a primitive-valued ExprObj.
  z3::expr Create(const ExprObj* op) {
    // Expression translation only happens with a live solver: every public
    // entry point that can reach a visitor materializes first.
    TVM_FFI_ICHECK(solver.has_value());
    auto ref = ffi::GetRef<Expr>(op).as_or_throw<PrimExpr>();
    PrimType dtype = ref.ty();
    std::string name = ns.GetNewName(ref);
    /// TVM max_val can't handle uint64 max correctly, so we special case it here
    if (dtype.MatchesCode(DLDataTypeCode::kDLBool)) {
      return ctx->bool_const(name.c_str());
    } else {
      z3::expr e = ctx->int_const(name.c_str());
      if (dtype.MatchesCode(DLDataTypeCode::kDLUInt) && dtype.bits() == 64) {
        solver->add(ctx->int_val(0) <= e && e <= ctx->int_val((uint64_t)UINT64_MAX));
      } else {
        auto min_val = min_value(dtype).as_or_throw<IntImm>()->value;
        auto max_val = max_value(dtype).as_or_throw<IntImm>()->value;
        solver->add(IntegerValue(*ctx, min_val) <= e && e <= IntegerValue(*ctx, max_val));
      }
      return e;
    }
  }

  struct Scope {
    enum Kind {
      BindValue,
      BindRange,
      Constraint,
    } kind;
    ffi::Optional<Var> var;
    ffi::Optional<PrimExpr> value;
    ffi::Optional<PrimExpr> begin;
    ffi::Optional<PrimExpr> extent;
    ffi::Optional<PrimExpr> constraint;
    /// Assume-mode constraints keep side-effectful expressions memoized for
    /// the lifetime of their scope. This flag preserves that behavior during
    /// deferred replay.
    bool is_assume = false;
  };

  /// @brief scope_stack memorizes existing constraint and bindings
  ///        to generate SMTLIB2 representation with comments
  std::vector<std::vector<Scope>> scope_stack_;

  /// @brief Per-scope memoized side-effect expressions, parallel to scope_stack_.
  std::vector<std::vector<PrimExpr>> scope_side_effects_;

  // Context premises append to one ordered journal. Removal clears the whole
  // journal and solver. Temporary query predicates never enter this journal.
  void AddPredicate(const PrimExpr& constraint, bool is_assume) {
    scope_stack_.back().push_back(Scope{Scope::Constraint, std::nullopt, std::nullopt, std::nullopt,
                                        std::nullopt, constraint, is_assume});
    if (solver) ApplyConstraint(constraint, is_assume, scope_side_effects_.size() - 1);
  }

  /// @brief Assert the next accepted predicate in the materialized solver.
  void ApplyConstraint(const PrimExpr& constraint, bool is_assume, size_t scope_index) {
    this->is_assume = is_assume;
    solver->add(VisitBool(constraint));
    this->is_assume = false;
    auto side_effect_exprs = std::move(side_effect_exprs_);
    side_effect_exprs_.clear();
    if (is_assume) {
      auto& keep = scope_side_effects_[scope_index];
      keep.insert(keep.end(), side_effect_exprs.begin(), side_effect_exprs.end());
    } else {
      for (const PrimExpr& expr : side_effect_exprs) {
        MemoErase(expr);
      }
    }
  }

  /// @brief Check trivil bad cases, return true if the expr is a bad case
  /// Z3 prover may take a long time to initialize (at least 200us),
  /// This optimization can speedup 30% of the test cases in our unit tests
  bool CheckTrivilBadCases(const PrimExpr& expr) {
    if (IsFreeNode(expr)) {
      return true;
    }
    auto checkTrivilCmp = [this](const PrimExpr& lhs, const PrimExpr& rhs) {
      if (IsFreeNode(lhs) && rhs->IsInstance<IntImmObj>()) {
        return true;
      }
      if (IsFreeNode(rhs) && lhs->IsInstance<IntImmObj>()) {
        return true;
      }
      if (IsFreeNode(lhs) && IsFreeNode(rhs)) {
        return true;
      }
      // cast(free_var, 'xxx') == constant
      if (auto cast = lhs.as<prim::CastObj>()) {
        if (IsFreeNode(cast->value) && rhs->IsInstance<IntImmObj>()) {
          return true;
        }
      }
      // constant == cast(free_var, 'xxx')
      if (auto cast = rhs.as<prim::CastObj>()) {
        if (IsFreeNode(cast->value) && lhs->IsInstance<IntImmObj>()) {
          return true;
        }
      }
      return false;
    };
    if (auto eq = expr.as<prim::EQObj>()) {
      auto lhs = eq->a;
      auto rhs = eq->b;
      return checkTrivilCmp(lhs, rhs);
    } else if (auto ne = expr.as<prim::NEObj>()) {
      auto lhs = ne->a;
      auto rhs = ne->b;
      return checkTrivilCmp(lhs, rhs);
    }
    return false;
  }

  /// @brief Check if the expression can be proved
  bool CanProve(const PrimExpr& expr, const std::vector<Constraint>& temporary_predicates) {
    // Z3 is only a fallback. Any failure (including z3::exception thrown by the
    // solver) must degrade to "cannot prove" instead of escaping to the caller.
    try {
      if (!IsZ3SupportedExpr(expr.get())) return false;
      // The trivial-bad-case check below consults the memo (IsFreeNode), so
      // the journal must be replayed first for it to see the bound vars.
      Materialize();
      if (temporary_predicates.empty() && CheckTrivilBadCases(expr)) return false;
      z3::expr_vector constr = TemporaryAssumptions(temporary_predicates);
      constr.push_back(!ConvertBool(expr));
      auto result = solver->check(constr);
      return result == z3::unsat;
    } catch (const z3::exception&) {
      // Materialization or translation may have installed only part of the
      // journal. Keep the accepted facts, but never reuse that partial solver;
      // the next proving query must replay them into a fresh context.
      ResetSolver();
      return false;
    }
  }

  // Binding translations are context-derived. A reset discards both the raw
  // journal and translations; temporary assumptions never alter that journal.
  void IngestBinding(const Var& var, const PrimExpr& value, bool allow_override = false) {
    if (!IsZ3SupportedExpr(var.get())) return;
    scope_stack_.back().push_back(Scope{Scope::BindValue, var, value});
    if (!solver) return;  // journaled; translated when the solver materializes
    ApplyBindValue(var, value);
  }

  void ApplyBindValue(const Var& var, const PrimExpr& value) {
    // A prior query or predicate may already have translated the free variable.
    // Keep that identity and assert its definition; replacing/dropping the memo
    // would disconnect earlier assertions from this additive binding.
    z3::expr var_expr = ConvertInt(var.as_or_throw<PrimExpr>());
    solver->add(var_expr == ConvertInt(value));
  }

  /// @brief Journal a variable range
  void IngestBinding(const Var& var, const Range& range, bool allow_override = false) {
    if (!IsZ3SupportedExpr(var.get())) return;
    scope_stack_.back().push_back(
        Scope{Scope::BindRange, var, std::nullopt, range->begin, range->extent});
    if (!solver) return;  // journaled; translated when the solver materializes
    ApplyBindRange(var, range->begin, range->extent);
  }

  void ApplyBindRange(const Var& var, const PrimExpr& begin, const PrimExpr& extent) {
    // Reuse an existing free-variable translation so an additive range also
    // constrains occurrences translated by earlier predicates or queries.
    auto var_expr = ConvertInt(var.as_or_throw<PrimExpr>());

    // 2. Add constraint on the placeholder
    //    when min_expr >= max_expr, the range is empty, which is under undefined behavior
    //    instead of adding an unsat constraint, we just skip the range constraint to leave it a
    //    free var
    //
    //    NOTE: begin + extent builds a fresh AddObj that is not folded, so we must
    //    test IsConstInt on begin and extent individually and add the two constants
    //    in C++. Otherwise this fast path is never taken and we always emit the more expensive
    //    symbolic constraint below.
    if (auto min_imm = begin.as<IntImm>(), extent_imm = extent.as<IntImm>();
        min_imm.has_value() && extent_imm.has_value()) {
      const ffi::BigInt& min_value = (*min_imm)->value;
      ffi::BigInt max_value = min_value + (*extent_imm)->value;
      if (min_value < max_value) {
        solver->add(IntegerValue(*ctx, min_value) <= var_expr);
        solver->add(var_expr < IntegerValue(*ctx, max_value));
      }
    } else {
      PrimExpr prim_var = var.as_or_throw<PrimExpr>();
      solver->add(ConvertBool(extent <= 0 || (begin <= prim_var && prim_var < begin + extent)));
    }
  }

  void ResetSolver() {
    // Destroy every Z3 expression before its owning context. Keep only resource
    // configuration and the raw journal, which can be replayed after a failure.
    solver.reset();
    memo_.clear();
    z3_pool_.clear();
    free_slots_.clear();
    side_effect_exprs_.clear();
    for (auto& effects : scope_side_effects_) effects.clear();
    ns = Namespace();
    ctx.reset();
    is_assume = false;
  }

  void Reset() {
    ResetSolver();
    scope_side_effects_ = {{}};
    scope_stack_ = {{}};
  }

  void CopyFrom(const Self& other_) {
    // Copy the complete raw journal, not flattened solver assertions or handles
    // into another context. The independent copy stays lazy and replays in order.
    Reset();
    scope_stack_ = other_.scope_stack_;
    scope_side_effects_.assign(scope_stack_.size(), {});
    timeout_ms = other_.timeout_ms;
    rlimit = other_.rlimit;
  }

  /// @brief Set timeout in milliseconds
  void SetTimeoutMs(unsigned timeout_ms) {
    this->timeout_ms = timeout_ms;
    if (!solver) return;  // stored; applied when the solver materializes
    solver->set("timeout", timeout_ms);
  }

  /// @brief Set max steps
  void SetRLimit(unsigned rlimit) {
    this->rlimit = rlimit;
    if (!solver) return;  // stored; applied when the solver materializes
    solver->set("rlimit", rlimit);
  }

  // Convert temporary predicates before a solver push: expression memoization
  // may add universally valid dtype bounds, which must outlive cached handles.
  // The predicates themselves remain assumptions and never enter the journal.
  z3::expr_vector TemporaryAssumptions(const std::vector<Constraint>& predicates) {
    z3::expr_vector assumptions(*ctx);
    for (const Constraint& fact : predicates) {
      if (const auto* binding = fact.as<BindingConstraintObj>()) {
        if (IsZ3SupportedExpr(binding->var.get()) && IsZ3SupportedExpr(binding->value.get()))
          assumptions.push_back(ConvertInt(binding->var.as_or_throw<PrimExpr>()) ==
                                ConvertInt(binding->value));
      } else if (const auto* predicate = fact.as<PredicateConstraintObj>()) {
        if (IsZ3SupportedExpr(predicate->condition.get()))
          assumptions.push_back(ConvertBool(predicate->condition));
      }
    }
    return assumptions;
  }

  void AddScopeDebugMsg(std::ostream& ss) {
    for (const auto& scope : scope_stack_) {
      ss << "; Entering Scope\n";
      for (const auto& s : scope) {
        switch (s.kind) {
          case Scope::Constraint:
            ss << "; constraint: " << s.constraint.value() << "\n";
            break;
          case Scope::BindValue:
            ss << "; bind value: " << s.var.value() << " = " << s.value.value() << "\n";
            break;
          case Scope::BindRange:
            ss << "; bind range: " << s.var.value() << " in [" << s.begin.value() << ", "
               << s.begin.value() + s.extent.value() << ")\n";
            break;
        }
      }
    }
  }

  /// @brief Render the current facts and optional proof query, including query-local predicates.
  ffi::String GetSMTLIB2(const ffi::Optional<PrimExpr>& expr,
                         const std::vector<Constraint>& temporary_predicates) {
    try {
      Materialize();
      z3::expr_vector assumptions = TemporaryAssumptions(temporary_predicates);
      if (expr) assumptions.push_back(!ConvertBool(*expr));
      std::stringstream ss;
      ss << "(set-option :timeout " << timeout_ms << ")\n";
      AddScopeDebugMsg(ss);
      if (expr) ss << "; Trying to prove: " << *expr << "\n";
      solver->push();
      solver->add(assumptions);
      ss << solver->to_smt2();
      solver->pop();
      return ss.str();
    } catch (...) {
      // Local Z3 handles have unwound before the context is destroyed. A failed
      // debug query must not leave temporary assertions or a partial translation.
      ResetSolver();
      throw;
    }
  }

  /// @brief Get the statistics of the solver
  ffi::String GetStats() {
    Materialize();
    std::stringstream ss;
    ss << solver->statistics();
    return ss.str();
  }

  ffi::String GetModel(const PrimExpr& expr, const std::vector<Constraint>& temporary_predicates) {
    try {
      Materialize();
      z3::expr_vector assumptions = TemporaryAssumptions(temporary_predicates);
      assumptions.push_back(!ConvertBool(expr));
      solver->set("model", true);
      solver->push();
      solver->add(assumptions);
      auto result = solver->check();
      ffi::String model_str;
      if (result == z3::sat) {
        z3::model m = solver->get_model();
        std::map<std::string, z3::expr> model_map;
        for (unsigned i = 0; i < m.size(); i++) {
          z3::func_decl d = m[i];
          model_map.emplace(d.name().str(), m.get_const_interp(d));
        }
        std::stringstream ss;
        for (const auto& [k, v] : model_map) {
          ss << "  " << k << " = " << v << "\n";
        }
        model_str = ss.str();
      }
      solver->pop();
      solver->set("model", false);
      return model_str;
    } catch (...) {
      ResetSolver();
      throw;
    }
  }

  /*!
   * \brief Count the number of distinct integer values satisfying current constraints.
   *
   * Uses Z3's model enumeration (AllSAT pattern) to count solutions:
   * 1. Find a satisfying assignment
   * 2. Add a blocking clause to exclude it
   * 3. Repeat until UNSAT
   *
   * \param var The variable to count values for
   * \param max_count Safety limit on enumeration
   * \param min_consecutive Minimum consecutive count requirement (0 to disable)
   * \return Number of satisfying values, -1 on error, -2 if min_consecutive constraint not met
   */
  int64_t CountSatisfyingValues(const Var& var, int64_t max_count, int64_t min_consecutive,
                                const std::vector<Constraint>& temporary_predicates) {
    if (!IsZ3SupportedExpr(var.get())) {
      return -1;
    }

    int64_t count = 0;
    std::vector<int64_t> found_values;
    try {
      Materialize();
      z3::expr_vector assumptions = TemporaryAssumptions(temporary_predicates);
      z3::expr z3_var = ConvertInt(var.as_or_throw<PrimExpr>());
      solver->set("model", true);
      solver->push();
      solver->add(assumptions);

      while (count < max_count) {
        auto result = solver->check();
        if (result != z3::sat) {
          break;  // No more solutions
        }

        z3::model m = solver->get_model();
        z3::expr val_expr = m.eval(z3_var, true);

        // Extract the integer value from Z3 expression
        int64_t val;
        if (val_expr.is_numeral()) {
          val = val_expr.get_numeral_int64();
        } else {
          // If we can't get a concrete value, stop enumeration
          break;
        }

        found_values.push_back(val);
        count++;

        // Add blocking clause: var != val (exclude this solution)
        solver->add(z3_var != ctx->int_val(val));
      }

      solver->pop();
      solver->set("model", false);

      // Clear any side effects from visiting the variable
      for (const auto& expr : side_effect_exprs_) {
        MemoErase(expr);
      }
      side_effect_exprs_.clear();
    } catch (...) {
      ResetSolver();
      throw;
    }

    // Check minimum consecutive constraint if enabled
    if (min_consecutive > 0 && count > 0) {
      // Sort the values to check consecutive groups
      std::sort(found_values.begin(), found_values.end());

      // Check that all values form groups of at least min_consecutive consecutive numbers
      int64_t consecutive_count = 1;
      for (size_t i = 1; i < found_values.size(); i++) {
        if (found_values[i] == found_values[i - 1] + 1) {
          // Consecutive value
          consecutive_count++;
        } else {
          // Gap found, check if the previous group meets the minimum
          if (consecutive_count < min_consecutive) {
            return -2;  // Previous group too small
          }
          consecutive_count = 1;  // Start new group
        }
      }
      // Check the last group
      if (consecutive_count < min_consecutive) {
        return -2;  // Last group too small
      }
    }

    return count;
  }

 private:
  using Z3BinOp = z3::expr (*)(const z3::expr&, const z3::expr&);

  std::vector<PrimExpr> side_effect_exprs_;
  bool is_assume = false;

  z3::expr ConvertBool(const PrimExpr& e, bool is_assume = false) {
    this->is_assume = is_assume;
    auto res = VisitBool(e);
    for (auto& expr : side_effect_exprs_) {
      MemoErase(expr);
    }
    side_effect_exprs_.clear();
    this->is_assume = false;
    return res;
  }

  z3::expr ConvertInt(const PrimExpr& e, bool is_assume = false) {
    this->is_assume = is_assume;
    auto res = VisitInt(e);
    for (auto& expr : side_effect_exprs_) {
      MemoErase(expr);
    }
    side_effect_exprs_.clear();
    this->is_assume = false;
    return res;
  }

  /// @brief Visit expression with memoization
  z3::expr Dispatch(const Expr& expr) override {
    PrimExpr e = expr.as_or_throw<PrimExpr>();
    if (const z3::expr* hit = MemoGet(e)) {
      return *hit;
    }
    auto res = Base::Dispatch(e);
    auto side_effect = SideEffect(e);
    if (side_effect <= CallEffectKind::kPure) {
      MemoPut(e, res);
    } else if (side_effect <= CallEffectKind::kReadState) {
      MemoPut(e, res);
      side_effect_exprs_.emplace_back(e);
    } else {
      if (is_assume) {
        MemoPut(e, res);
      }
      side_effect_exprs_.emplace_back(e);
    }
    return res;
  }

  /// @brief Check if the expression is a free node having no constraints
  bool IsFreeNode(const PrimExpr& e) {
    if (memo_.count(e)) {
      return false;
    }
    // Keep the conservative shortcut used when bitwise operations were calls.
    return e->IsInstance<CallObj>() || e->IsInstance<prim::LShiftObj>() ||
           e->IsInstance<prim::RShiftObj>() || e->IsInstance<prim::BitwiseAndObj>() ||
           e->IsInstance<prim::BitwiseOrObj>() || e->IsInstance<prim::BitwiseXorObj>() ||
           e->IsInstance<prim::BitwiseNotObj>() || e->IsInstance<TensorLoadObj>() ||
           (e->IsInstance<prim::CastObj>() &&
            !IsZ3SupportedExpr(e.as_or_throw<prim::Cast>()->value.get()));
  }

  /// @brief Check if the expression type is supported by z3 integer operations.
  static bool IsZ3SupportedExpr(const ExprObj* expr) {
    TVM_FFI_DCHECK(expr != nullptr);
    TVM_FFI_DCHECK(!expr->ExprObj::ty.as<MissingType>().has_value());
    PrimType prim_ty = expr->ExprObj::ty.as_or_throw<PrimType>();
    return (prim_ty->dtype.code == static_cast<uint8_t>(DLDataTypeCode::kDLInt) ||
            prim_ty->dtype.code == static_cast<uint8_t>(DLDataTypeCode::kDLUInt) ||
            prim_ty->dtype.code == static_cast<uint8_t>(DLDataTypeCode::kDLBool)) &&
           prim_ty->dtype.lanes == 1;
  }

  /// @brief Visit the expression and convert it into z3 integer expression
  z3::expr VisitInt(const PrimExpr& expr) {
    auto e = Dispatch(expr);
    if (e.is_bool()) {
      return z3::ite(e, ctx->int_val(1), ctx->int_val(0));
    } else {
      return e;
    }
  }

  /// @brief Visit the expression and convert it into z3 boolean expression
  z3::expr VisitBool(const PrimExpr& e) {
    auto expr = Dispatch(e);
    if (expr.is_bool()) {
      return expr;
    } else {
      return expr != ctx->int_val(0);
    }
  }

  /// @brief Helper function to visit binary arithmetic operations
  z3::expr VisitArith(Z3BinOp signed_op, const ExprObj* op, const PrimExpr& a, const PrimExpr& b) {
    if (IsZ3SupportedExpr(a.get()) && IsZ3SupportedExpr(b.get())) {
      return signed_op(VisitInt(a), VisitInt(b));
    } else {
      return Create(op);
    }
  }

  z3::expr Dispatch_(const prim::LetObj* op) override {
    if (!IsZ3SupportedExpr(op->var.get()) || !IsZ3SupportedExpr(op->value.get())) return Create(op);
    z3::expr value = VisitInt(op->value);
    // A lexical binding must not survive a successful query. Dependent expression
    // translations also change under the binding, so save the whole memo rather
    // than trying to identify dependencies or merely restoring the variable key.
    struct RestoreMemo {
      Impl* self;
      decltype(memo_) memo;
      decltype(z3_pool_) pool;
      decltype(free_slots_) free_slots;
      decltype(side_effect_exprs_) side_effects;
      ~RestoreMemo() {
        self->memo_ = std::move(memo);
        self->z3_pool_ = std::move(pool);
        self->free_slots_ = std::move(free_slots);
        self->side_effect_exprs_ = std::move(side_effects);
      }
    } restore{this, memo_, z3_pool_, free_slots_, side_effect_exprs_};
    memo_.clear();
    z3_pool_.clear();
    free_slots_.clear();
    side_effect_exprs_.clear();
    // Keep free-variable identities connected to the surrounding solver facts.
    // Recompute composite expressions, which may depend on the lexical binding.
    // The name supply remains monotonic so temporary placeholders cannot alias
    // future expressions after restoring the memo.
    for (const auto& [expr, slot] : restore.memo) {
      if (expr.as<VarObj>() && !expr.same_as(op->var)) MemoPut(expr, *restore.pool[slot]);
    }
    if (IsZ3SupportedExpr(op->var.get())) MemoPut(op->var.as_or_throw<PrimExpr>(), value);
    return Dispatch(op->body);
  }
  z3::expr Dispatch_(const prim::CastObj* op) override {
    // if the inner dtype is valid, we just visit it
    if (IsZ3SupportedExpr(op->value.get()) && IsZ3SupportedExpr(op)) {
      return WrapToType(VisitInt(op->value), op->value.ty(), op->ty.as_or_throw<PrimType>());
    } else {
      // otherwise, we create a new free z3 variable
      return Create(op);
    }
  }
  /// @brief The value of a cast to or from an unsigned type, which wraps around: 0x80000000 as
  ///        an int32 is -2^31, and -1 as a uint32 is 2^32 - 1. A cast between signed types keeps
  ///        the value, also to a narrower type: the value is taken to fit.
  z3::expr WrapToType(const z3::expr& value, const PrimType& from, const PrimType& to) {
    bool from_unsigned = from.MatchesCode(DLDataTypeCode::kDLUInt);
    bool to_unsigned = to.MatchesCode(DLDataTypeCode::kDLUInt);
    if (from.MatchesCode(DLDataTypeCode::kDLBool) || to.MatchesCode(DLDataTypeCode::kDLBool) ||
        (!from_unsigned && !to_unsigned)) {
      return value;
    }
    // An unsigned value always fits a wider type, and an unsigned type of the same width.
    if (from_unsigned && (to.bits() > from.bits() || (to_unsigned && to.bits() == from.bits()))) {
      return value;
    }
    ffi::BigInt range = ffi::BigInt(1) << to.bits();
    ffi::BigInt lowest = to_unsigned ? ffi::BigInt(0) : -(ffi::BigInt(1) << (to.bits() - 1));
    z3::expr low = IntegerValue(*ctx, lowest);
    z3::expr size = IntegerValue(*ctx, range);
    return z3::ite(low <= value && value < low + size, value, z3::mod(value - low, size) + low);
  }
  z3::expr Dispatch_(const VarObj* op) override { return Create(op); }
  z3::expr Dispatch_(const TensorLoadObj* op) override { return Create(op); }
  z3::expr Dispatch_(const prim::MinObj* op) override {
    auto a = VisitInt(op->a);
    auto b = VisitInt(op->b);
    return z3::ite(a < b, a, b);
  }
  z3::expr Dispatch_(const prim::MaxObj* op) override {
    auto a = VisitInt(op->a);
    auto b = VisitInt(op->b);
    return z3::ite(a > b, a, b);
  }
  // TVM Div/Mod are truncated (round toward zero), while Z3's native operator/
  // and operator% are Euclidean. Using the raw operators is unsound once the
  // dividend can be negative, so we implement truncating helpers explicitly.
  static z3::expr truncdiv(const z3::expr& a, const z3::expr& b) {
    z3::expr abs_a = z3::ite(a >= 0, a, -a);
    z3::expr abs_b = z3::ite(b >= 0, b, -b);
    // |a| / |b| is exact (Euclidean == truncated for non-negative operands).
    z3::expr q = abs_a / abs_b;
    return z3::ite((a >= 0) == (b >= 0), q, -q);
  }
  static z3::expr truncmod(const z3::expr& a, const z3::expr& b) {
    // TVM Mod follows the sign of the dividend: a - b * truncdiv(a, b).
    return a - b * truncdiv(a, b);
  }
  static z3::expr floordiv(const z3::expr& a, const z3::expr& b) {
    return z3::ite(b > 0, a / b, -((-a) / b));
  }
  static z3::expr floormod(const z3::expr& a, const z3::expr& b) {
    return z3::ite(b > 0, a % b, -((-a) % b));
  }
  z3::expr Dispatch_(const prim::AddObj* op) override {
    return VisitArith(z3::operator+, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::SubObj* op) override {
    return VisitArith(z3::operator-, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::MulObj* op) override {
    return VisitArith(z3::operator*, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::DivObj* op) override {
    return VisitArith(truncdiv, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::ModObj* op) override {
    return VisitArith(truncmod, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::FloorDivObj* op) override {
    return VisitArith(floordiv, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::FloorModObj* op) override {
    return VisitArith(floormod, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::EQObj* op) override {
    return VisitArith(z3::operator==, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::NEObj* op) override {
    return VisitArith(z3::operator!=, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::LTObj* op) override {
    return VisitArith(z3::operator<, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::LEObj* op) override {
    return VisitArith(z3::operator<=, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::GTObj* op) override {
    return VisitArith(z3::operator>, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::GEObj* op) override {
    return VisitArith(z3::operator>=, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::AndObj* op) override {
    return VisitBool(op->a) && VisitBool(op->b);
  }
  z3::expr Dispatch_(const prim::OrObj* op) override {
    return VisitBool(op->a) || VisitBool(op->b);
  }
  z3::expr Dispatch_(const prim::NotObj* op) override { return !VisitBool(op->a); }
  z3::expr Dispatch_(const prim::SelectObj* op) override {
    return z3::ite(VisitBool(op->condition), VisitInt(op->true_value), VisitInt(op->false_value));
  }
  z3::expr Dispatch_(const IntImmObj* op) override { return IntegerValue(*ctx, op->value); }

  z3::expr Dispatch_(const prim::BitwiseAndObj* op) override {
    return VisitBitwiseOp(z3::operator&, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::BitwiseOrObj* op) override {
    return VisitBitwiseOp(z3::operator|, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::BitwiseXorObj* op) override {
    return VisitBitwiseOp(z3::operator^, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::LShiftObj* op) override {
    return VisitShiftOp(z3::shl, op, op->a, op->b);
  }
  z3::expr Dispatch_(const prim::RShiftObj* op) override {
    const PrimExpr& a = op->a;
    const PrimExpr& b = op->b;
    if (IsZ3SupportedExpr(a.get()) && IsZ3SupportedExpr(b.get())) {
      unsigned bit_width = std::max(a.ty().bits(), b.ty().bits());
      std::optional<int64_t> shift_amount;
      if (auto b_imm = b.as<IntImm>(); b_imm.has_value()) {
        shift_amount = (*b_imm)->value.as<int64_t>();
      }
      if (a.ty().MatchesCode(DLDataTypeCode::kDLInt) && shift_amount.has_value() &&
          0 <= *shift_amount && *shift_amount < bit_width && bit_width <= 64) {
        // Both powers of two fit in uint64_t. Wrap the unbounded input to its
        // signed value before dividing to model an arithmetic right shift.
        z3::expr a_expr = VisitInt(a);
        z3::expr half_range = ctx->int_val(uint64_t{1} << (bit_width - 1));
        z3::expr signed_value = z3::mod(a_expr + half_range, 2 * half_range) - half_range;
        return signed_value / ctx->int_val(uint64_t{1} << *shift_amount);
      }
    }
    // An unsigned value shifts in zeros, a signed one its sign bit.
    if (IsSigned(op)) return VisitShiftOp(z3::ashr, op, a, b);
    return VisitShiftOp(z3::lshr, op, a, b);
  }

  z3::expr Dispatch_(const CallObj* op) override {
    if (op->op.same_as(prim::if_then_else_op()) && op->args.size() == 3 &&
        IsZ3SupportedExpr(op->args[1].get()) && IsZ3SupportedExpr(op->args[2].get())) {
      // tir.if_then_else(cond, a, b) is a select-like ternary.
      return z3::ite(VisitBool(op->args[0].as_or_throw<PrimExpr>()),
                     VisitInt(op->args[1].as_or_throw<PrimExpr>()),
                     VisitInt(op->args[2].as_or_throw<PrimExpr>()));
    } else {
      // For other call nodes, create a free variable
      return Create(op);
    }
  }

  /// @brief Whether the type of an integer expression is signed. The result of a bit-vector
  ///        operation must be read back in the range of this type: 0x80000000 is -2^31 as an
  ///        int32 and 2^31 as a uint32.
  static bool IsSigned(const ExprObj* expr) {
    return expr->ty.as_or_throw<PrimType>().MatchesCode(DLDataTypeCode::kDLInt);
  }

  /// @brief Helper function to visit binary bitwise operations
  z3::expr VisitBitwiseOp(z3::expr (*op_func)(const z3::expr&, const z3::expr&), const ExprObj* op,
                          const PrimExpr& a, const PrimExpr& b) {
    unsigned bit_width = std::max(a.ty().bits(), b.ty().bits());

    if (IsZ3SupportedExpr(a.get()) && IsZ3SupportedExpr(b.get())) {
      return z3::bv2int(
          op_func(z3::int2bv(bit_width, VisitInt(a)), z3::int2bv(bit_width, VisitInt(b))),
          IsSigned(op));
    } else {
      return Create(op);
    }
  }

  /// @brief Helper function to visit unary bitwise not operation
  z3::expr Dispatch_(const prim::BitwiseNotObj* op) override {
    const PrimExpr& a = op->a;

    if (IsZ3SupportedExpr(a.get())) {
      // Cast integer to bit-vector, apply bitwise not, then cast back.
      unsigned bit_width = a.ty().bits();
      z3::expr a_int = VisitInt(a);
      z3::expr a_bv = z3::int2bv(bit_width, a_int);
      return z3::bv2int(~a_bv, IsSigned(op));
    } else {
      return Create(op);
    }
  }

  /// @brief Helper function to visit shift operations
  z3::expr VisitShiftOp(z3::expr (*op_func)(const z3::expr&, const z3::expr&), const ExprObj* op,
                        const PrimExpr& a, const PrimExpr& b) {
    // Shift operations require integer types for both operands
    if (IsZ3SupportedExpr(a.get()) && IsZ3SupportedExpr(b.get())) {
      z3::expr a_expr = VisitInt(a);
      z3::expr b_expr = VisitInt(b);

      // Rely on Z3's native bit-vector shift behavior. We must NOT add hard
      // assertions such as `b_expr >= 0` to the solver here: solver.add() has no
      // matching push/pop in this path, so the assertion would permanently
      // poison the shared solver and make all subsequent unrelated proofs about
      // `b` unsound.
      unsigned bit_width = std::max(a.ty().bits(), b.ty().bits());
      z3::expr a_bv = z3::int2bv(bit_width, a_expr);
      z3::expr b_bv = z3::int2bv(bit_width, b_expr);

      // Perform the shift in bit-vector domain, then cast back to int.
      z3::expr result_bv = op_func(a_bv, b_bv);
      return z3::bv2int(result_bv, IsSigned(op));
    } else {
      return Create(op);
    }
  }

  z3::expr DispatchDefault_(const Object* op) override {
    // Z3 is a best-effort fallback that runs only after the native analyzers
    // have already failed. An unsupported node must not crash the build, so we
    // model it as a fresh unconstrained free variable, which keeps the proof
    // sound (it can only make CanProve more conservative).
    return Create(static_cast<const ExprObj*>(op));
  }
};

TVM_TIRX_DLL bool Z3Prover::IsEnabled() const { return true; }
TVM_TIRX_DLL bool Z3Prover::CanProve(const PrimExpr& expr) {
  detail::TempConstraintScope query(impl_->analyzer);
  return impl_->CanProve(expr, detail::TempConstraintScope::Query(impl_->analyzer));
}
void Z3Prover::IngestBinding(const Var& var, const Range& new_range) {
  return impl_->IngestBinding(var, new_range, true);
}
void Z3Prover::IngestBinding(const Var& var, const PrimExpr& expr) {
  return impl_->IngestBinding(var, expr, true);
}
void Z3Prover::IngestPredicate(const PrimExpr& constraint) {
  impl_->AddPredicate(constraint, false);
}
ffi::String Z3Prover::GetSMTLIB2(const ffi::Optional<PrimExpr> expr) {
  detail::TempConstraintScope query(impl_->analyzer);
  return impl_->GetSMTLIB2(expr, detail::TempConstraintScope::Query(impl_->analyzer));
}
void Z3Prover::SetTimeoutMs(unsigned timeout_ms) { impl_->SetTimeoutMs(timeout_ms); }
void Z3Prover::SetRLimit(unsigned max_step) { impl_->SetRLimit(max_step); }
void Z3Prover::Reset() {
  // Drop journal, solver, translations and names together; retain resource limits.
  impl_->Reset();
}

void Z3Prover::CopyFrom(const Z3Prover& other) { impl_->CopyFrom(*other.impl_); }
ffi::String Z3Prover::GetStats() {
  detail::TempConstraintScope query(impl_->analyzer);
  return impl_->GetStats();
}
ffi::String Z3Prover::GetModel(const PrimExpr& expr) {
  detail::TempConstraintScope query(impl_->analyzer);
  return impl_->GetModel(expr, detail::TempConstraintScope::Query(impl_->analyzer));
}
TVM_TIRX_DLL int64_t Z3Prover::CountSatisfyingValues(const Var& var, int64_t max_count,
                                                     int64_t min_consecutive) {
  detail::TempConstraintScope query(impl_->analyzer);
  return impl_->CountSatisfyingValues(var, max_count, min_consecutive,
                                      detail::TempConstraintScope::Query(impl_->analyzer));
}
Z3Prover::Z3Prover(AnalyzerObj* parent) : impl_(std::make_unique<Impl>(parent)) {}
TVM_TIRX_DLL Z3Prover::~Z3Prover() = default;

}  // namespace tvm::sym

#else  // TVM_USE_Z3

#include <tvm/ir/prim/expr.h>
#include <tvm/sym/analyzer.h>

#include "constraint_helpers.h"
#include "tvm/ffi/string.h"
#include "tvm/ir/expr.h"

namespace tvm::sym {

using namespace ffi;

// Stub implementation used when Z3 support is not built. All proving queries
// conservatively report "cannot prove" while keeping the public API available.
class Z3Prover::Impl {
 public:
  explicit Impl(AnalyzerObj* owner) : analyzer(owner) {}
  AnalyzerObj* analyzer;
};

TVM_TIRX_DLL bool Z3Prover::IsEnabled() const { return false; }
TVM_TIRX_DLL bool Z3Prover::CanProve(const PrimExpr& expr) {
  detail::TempConstraintScope query(impl_->analyzer);
  return false;
}
void Z3Prover::IngestBinding(const Var& var, const Range& new_range) {}
void Z3Prover::IngestBinding(const Var& var, const PrimExpr& expr) {}
void Z3Prover::IngestPredicate(const PrimExpr& constraint) {}
ffi::String Z3Prover::GetSMTLIB2(const ffi::Optional<PrimExpr> expr) {
  detail::TempConstraintScope query(impl_->analyzer);
  return "; Z3 Prover is disabled.";
}
void Z3Prover::SetTimeoutMs(unsigned timeout_ms) {}
void Z3Prover::SetRLimit(unsigned rlimit) {}
ffi::String Z3Prover::GetModel(const PrimExpr& expr) {
  detail::TempConstraintScope query(impl_->analyzer);
  return "; Z3 Prover is disabled.";
}
TVM_TIRX_DLL int64_t Z3Prover::CountSatisfyingValues(const Var& var, int64_t max_count,
                                                     int64_t min_consecutive) {
  detail::TempConstraintScope query(impl_->analyzer);
  return -1;  // Z3 disabled, return error
}

void Z3Prover::Reset() {
  // The disabled backend has no context-derived state.
}
void Z3Prover::CopyFrom(const Z3Prover& other) {}
ffi::String Z3Prover::GetStats() {
  detail::TempConstraintScope query(impl_->analyzer);
  return "; Z3 Prover is disabled.";
}
Z3Prover::Z3Prover(AnalyzerObj* parent) : impl_(std::make_unique<Impl>(parent)) {}
TVM_TIRX_DLL Z3Prover::~Z3Prover() = default;

}  // namespace tvm::sym

#endif  // TVM_USE_Z3
