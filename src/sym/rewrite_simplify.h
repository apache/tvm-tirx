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
 * \file rewrite_simplify.h
 * \brief Rewrite-rule based simplification.
 */
#ifndef TVM_SYM_REWRITE_SIMPLIFY_H_
#define TVM_SYM_REWRITE_SIMPLIFY_H_

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/cow.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/pattern_match.h>
#include <tvm/sym/analyzer.h>

#include <algorithm>
#include <unordered_map>
#include <vector>

#include "const_fold.h"
#include "known_comparisons.h"
#include "simplify_base.h"

namespace tvm {
namespace sym {

/* \brief Usage counters for RewriteSimplifier
 *
 * These are intended for debug and testing purposes, to ensure that
 * PrimExpr simplifications and TIR passes do not require an excessive
 */
struct RewriteSimplifierStatsObj : ffi::Object {
  int64_t nodes_visited{0};
  int64_t constraints_entered{0};
  int64_t rewrites_attempted{0};
  int64_t rewrites_performed{0};
  int64_t max_recursive_depth{0};
  int64_t num_recursive_rewrites{0};

  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<RewriteSimplifierStatsObj>()
        .def_ro("nodes_visited", &RewriteSimplifierStatsObj::nodes_visited)
        .def_ro("constraints_entered", &RewriteSimplifierStatsObj::constraints_entered)
        .def_ro("rewrites_attempted", &RewriteSimplifierStatsObj::rewrites_attempted)
        .def_ro("rewrites_performed", &RewriteSimplifierStatsObj::rewrites_performed)
        .def_ro("max_recursive_depth", &RewriteSimplifierStatsObj::max_recursive_depth)
        .def_ro("num_recursive_rewrites", &RewriteSimplifierStatsObj::num_recursive_rewrites);
  }
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("sym.RewriteSimplifierStats", RewriteSimplifierStatsObj,
                                    ffi::Object);
};

struct RewriteSimplifierStats : ffi::ObjectRef {
  explicit RewriteSimplifierStats(RewriteSimplifierStatsObj data) {
    data_ = ffi::make_object<RewriteSimplifierStatsObj>(data);
  }

  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(RewriteSimplifierStats, ffi::ObjectRef,
                                                RewriteSimplifierStatsObj);
  TVM_DEFINE_OBJECT_REF_COW_METHOD(RewriteSimplifierStatsObj);
};

/*!
 * \brief Rewrite-based simplifier.
 *
 * This class can be inheritated for other simplifiers.
 */
class RewriteSimplifier::Impl : public SimplifierBase {
 public:
  using SimplifierBase::Mutate;
  using SimplifierBase::Mutate_;

  explicit Impl(AnalyzerObj* parent) : SimplifierBase(parent) {}

  UnchangedOr<ffi::Any> Mutate(ffi::AnyView value,
                               InplaceMode inplace_mode = InplaceMode::kDisallow) override;

  void SetBinding(const Var& var, const PrimExpr& info, bool override_info);
  UnchangedOr<Expr> Mutate_(const CallObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<Expr> Mutate_(const VarObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::AddObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseAndObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseOrObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseXorObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::LShiftObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::RShiftObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::SubObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::MulObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::DivObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::ModObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::FloorDivObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::FloorModObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::MinObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::MaxObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::EQObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::NEObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::LTObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::LEObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::GTObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::GEObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::AndObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::OrObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::NotObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::SelectObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::CastObj* op, InplaceMode inplace_mode) override;
  UnchangedOr<PrimExpr> Mutate_(const prim::LetObj* op, InplaceMode inplace_mode) override;

  void AddPredicate(const PrimExpr& constraint, bool is_assume);

  KnownComparisons known_comparisons_;

  // Direct premise matching does not invoke simplification or other analyzers.
  CompareResult TryCompareKnown(const PrimExpr& lhs, const PrimExpr& rhs) const;

  RewriteSimplifierStats GetStatsCounters() const { return RewriteSimplifierStats(stats_); }

  void ResetStatsCounters() { stats_ = {}; }

  void SetMaximumRewriteSteps(int64_t maximum) { maximum_rewrite_steps_ = maximum; }

  AnalyzerObj* owner() const { return analyzer_; }

  void ResetContext() {
    var_map_.clear();
    literal_constraints_.clear();
    known_comparisons_ = {};
    // Limits and cumulative diagnostics survive environment changes. Recursion
    // belongs to the active query and cannot be reset underneath that query.
  }
  void CopyFrom(const Impl& other) {
    var_map_ = other.var_map_;
    literal_constraints_ = other.literal_constraints_;
    known_comparisons_ = other.known_comparisons_;
    maximum_rewrite_steps_ = other.maximum_rewrite_steps_;
  }

 protected:
  int64_t maximum_rewrite_steps_{0};
  RewriteSimplifierStatsObj stats_;

  void RecordAttemptedRewrite() { stats_.rewrites_attempted++; }
  void RecordRewrite() {
    stats_.rewrites_performed++;

    TVM_FFI_ICHECK(maximum_rewrite_steps_ <= 0 ||
                   stats_.rewrites_performed <= maximum_rewrite_steps_)
        << "RewriteSimplifier exceeded maximum number of rewrites allowed ("
        << maximum_rewrite_steps_ << ")";
  }

  // counter to record recursive rewrite depth.
  int64_t recur_depth_{0};
  // internal variable map
  std::unordered_map<Var, PrimExpr> var_map_;

  std::vector<PrimExpr> literal_constraints_;

  // maximum number of recursion allowed during a single pass.
  static const constexpr int64_t kMaxRecurDepth = 5;
  /*!
   * \brief try to compare x against val.
   * \param x The expression to be evaluated.
   * \param val The constant value.
   * \return comparison result.
   */
  CompareResult TryCompare(const PrimExpr& x, int64_t val);

  /*! Try to compare x against y
   *
   * \param x The lhs of the comparison
   * \param y The rhs of the comparison
   * \return comparison result.
   */
  CompareResult TryCompare(const PrimExpr& x, const PrimExpr& y);

  /*!
   * \brief Internal function to check whether or not to inline let.
   * \param op The let expr.
   * \return The inline decision.
   */
  bool CanInlineLet(const prim::LetObj* op);

  /*! \brief Internal function to apply constraints
   *
   * Tests whether the expression is known to be true or false based
   * on existing constraints.  If the expression or its negation
   * matches a constraint, return the boolean it should be replaced
   * with.  Otherwise, return false.
   */
  ffi::Optional<PrimExpr> TryMatchLiteralConstraint(const PrimExpr& expr) const;

  /*! \brief Rewrite rules for Less Than comparisons
   *
   * These are separate from the Mutate_(const LTObj*) method, as
   * they may required from rewrites of LT or LE.
   */
  PrimExpr ApplyRewriteRules(prim::LT node, InplaceMode inplace_mode);

  /*! \brief Rewrite rules for Equal comparisons
   *
   * These are separate from the Mutate_(const EQObj*) method, as
   * they may required from rewrites of LE or NE.
   */
  PrimExpr ApplyRewriteRules(prim::EQ node, InplaceMode inplace_mode);

  /*! \brief Rewrite rules for Equal comparisons
   *
   * These are separate from the Mutate_(const EQObj*) method, as
   * they may required from rewrites of LT, LE, or NE.
   */
  PrimExpr ApplyRewriteRules(prim::Not node, InplaceMode inplace_mode);

 private:
  // SimplifierBase::Mutate_ of a Select or if_then_else, which keeps the result for the query.
  template <typename TNode>
  Expr MutateConditional(const TNode* op);

  // Whether x >= val
  bool CanProveGreaterEqual(const PrimExpr& x, int64_t val) {
    return analyzer_->CanProveGreaterEqual(x, val);
  }
  // Whether x < val
  bool CanProveLess(const PrimExpr& x, int64_t val) { return analyzer_->CanProveLess(x, val); }
  bool CanProveGreaterEqual(const PrimExpr& x, const ffi::BigInt& val) {
    auto bound = val.as<int64_t>();
    return bound.has_value() && analyzer_->CanProveGreaterEqual(x, *bound);
  }
  bool CanProveLess(const PrimExpr& x, const ffi::BigInt& val) {
    auto bound = val.as<int64_t>();
    return bound.has_value() && analyzer_->CanProveLess(x, *bound);
  }
  // Whether x == val
  bool CanProveEqual(const PrimExpr& x, int64_t val) {
    // TODO(tqchen) refer back to super-analyzer.
    return TryCompare(x, val) == CompareResult::kEQ;
  }
  // Whether x is true
  bool CanProve(const PrimExpr& x) { return analyzer_->CanProve(x); }

  // Recursive rewrite x
  // we limit maximum depth of recursive rewrite allowed to
  // avoid infinite loop
  PrimExpr RecursiveRewrite(const PrimExpr& x, InplaceMode inplace_mode) {
    stats_.num_recursive_rewrites++;
    if (recur_depth_ >= kMaxRecurDepth) return x;
    struct DepthGuard {
      int64_t& depth;
      explicit DepthGuard(int64_t& depth) : depth(depth) { ++depth; }
      ~DepthGuard() { --depth; }
    } depth_guard(recur_depth_);
    stats_.max_recursive_depth = std::max(recur_depth_, stats_.max_recursive_depth);
    return Mutate(x, inplace_mode).ValueOrUnchanged(x);
  }

  template <typename TA>
  PConstWithTypeLike<TA> ZeroWithTypeLike(const Pattern<TA>& pattern) {
    return PConstWithTypeLike<TA>(pattern.derived(), 0);
  }

  template <typename TA>
  PConstWithTypeLike<TA> OneWithTypeLike(const Pattern<TA>& pattern) {
    return PConstWithTypeLike<TA>(pattern.derived(), 1);
  }
};

}  // namespace sym
}  // namespace tvm
#endif  // TVM_SYM_REWRITE_SIMPLIFY_H_
