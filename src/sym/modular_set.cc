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
 * \file modular_set.cc
 * \brief Modular set analysis
 */
#include <tvm/ffi/cast.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr_functor.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/pattern_match.h>
#include <tvm/sym/analyzer.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <utility>

#include "constraint_helpers.h"
#include "int_operator.h"

namespace tvm {
namespace sym {
using namespace tvm::prim;

namespace {
int64_t ExtendedEuclidean(int64_t a, int64_t b, int64_t* x, int64_t* y) {
  // Extended Euclidean algorithm
  // if a < 0, the problem can be convert into
  // |a|* (-x) + b * y = gcd(|a|, b)
  //
  // initial condition:
  // a * 0 + b * 1 = b
  // a * 1 + b * 0 = a
  int64_t s = 0, old_s = 1;
  int64_t r = b, old_r = a >= 0 ? a : -a;
  // Iteration (r2 < r1):
  // a * x1 + b * y1 = r1
  // a * x2 + b * y2 = r2
  // The above two eqs can derive the following eq (q = r1 / r2)
  // a * (x1 - x2 * q) + b * (y1 - y2 * q) = r1 - r2 * q = r3
  // Because r3 < r2, the iteration can eventually terminate
  while (r != 0) {
    int64_t q = old_r / r;
    int64_t tmp = old_r;
    old_r = r;
    r = tmp - q * r;
    tmp = old_s;
    old_s = s;
    s = tmp - q * s;
  }

  *x = a >= 0 ? old_s : -old_s;
  if (b != 0) {
    *y = (old_r - (*x) * a) / b;
  } else {
    *y = 1;
  }

  return old_r;
}
}  // namespace

TVM_FFI_STATIC_INIT_BLOCK() { ModularSetObj::RegisterReflection(); }

ModularSet::ModularSet(int64_t coeff, int64_t base) {
  auto node = ffi::make_object<ModularSetObj>();
  node->coeff = coeff;
  node->base = base;
  // finish construction.
  data_ = std::move(node);
}

// Pattern A (RM): auto-default repr from reflection produces
// "sym.ModularSet(coeff=..., base=...)"

ModularSet MakeModularSet(int64_t coeff, int64_t base) { return ModularSet(coeff, base); }

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("sym.ModularSet", MakeModularSet);
}

// internal entry for const int bound
struct ModularSetAnalyzer::Entry {
  int64_t coeff{1};
  int64_t base{0};

  Entry() = default;

  Entry(int64_t coeff, int64_t base) {
    if (coeff < 0) {
      // `analyzer->canonical_simplify()` can generate expressions with
      // negative coefficients (e.g. simplifying `floormod(-i, 2)`
      // into `floormod(i, -2) * -1`).  When this happens, the
      // ModularSet may enter a constraint based on this expression.
      //
      // Handling a negative coeff uses the same sign convention as
      // canonical_simplify, requiring that
      // `floormod(var, coeff) == -floormod(var, -coeff)`.
      coeff *= -1;
      base *= -1;
    }
    this->coeff = coeff;
    if (coeff != 0) {
      base = base % coeff;
      if (base < 0) base += coeff;
    }
    this->base = base;
  }

  bool is_const() const { return coeff == 0; }

  bool operator==(const Entry& other) const { return coeff == other.coeff && base == other.base; }

  bool operator==(const ModularSet& other) const {
    return other.defined() && coeff == other->coeff && base == other->base;
  }
};

class ModularSetAnalyzer::Impl final
    : public tvm::ExprFunctor<ModularSetAnalyzer::Entry(const Expr&)> {
 public:
  AnalyzerObj* owner() const { return parent_; }

  explicit Impl(AnalyzerObj* parent) : parent_(parent) {}

  void SetBinding(const Var& var, const ModularSet& info, bool allow_override) {
    if (!allow_override) {
      auto it = var_map_.find(var);
      if (it != var_map_.end()) {
        TVM_FFI_ICHECK(it->second == info)
            << "Trying to update var \'" << var << "\'"
            << " with a different const bound: "
            << "original=" << ModularSet(it->second.coeff, it->second.base) << ", new=" << info;
      }
    }
    var_map_[var] = Entry(info->coeff, info->base);
  }

  // Detect useful constraints and use them in the analysis scope.
  void AddPredicate(const PrimExpr& constraint) {
    if (auto fact = DetectPredicate(constraint)) UpdateByIntersect(fact->first, fact->second);
  }

  static std::optional<std::pair<Var, Entry>> DetectPredicate(const PrimExpr& constraint) {
    PVar<Var> var;
    PVar<IntImm> coeff, base;
    // pattern match interesting constraints
    if ((truncmod(var, coeff) == base).Match(constraint) ||
        (floormod(var, coeff) == base).Match(constraint)) {
      if (auto c = coeff.Eval()->value.as<int64_t>(), b = base.Eval()->value.as<int64_t>();
          c.has_value() && b.has_value()) {
        return std::pair{var.Eval(), Entry(*c, *b)};
      }
    }
    if ((var == base).Match(constraint) || (base == var).Match(constraint)) {
      if (auto b = base.Eval()->value.as<int64_t>(); b.has_value()) {
        // Entry represents coeff * n + base: coefficient 0 fixes the value to
        // base, whereas coefficient 1 would admit every integer.
        return std::pair{var.Eval(), Entry(0, *b)};
      }
    }
    return std::nullopt;
  }

  // Override visitor behaviors
  Entry DispatchDefault_(const ffi::Object* op) final { return Everything(); }

  Entry Dispatch_(const prim::LetObj* op) final {
    detail::TempConstraintScope scope(parent_);
    scope.AddBinding(op->var, op->value);
    return Dispatch(op->body);
  }

  Entry Dispatch_(const prim::CastObj* op) final {
    Entry value = Dispatch(op->value);
    PrimType to = op->ty.as_or_throw<PrimType>();
    // A cast that wraps around adds a multiple of 2^bits, so that only the power of two in the
    // coefficient is left.
    int bits = to.MatchesCode(DLDataTypeCode::kDLBool) ? 0 : std::min(to.bits(), 62);
    int64_t coeff = std::gcd(value.coeff, int64_t{1} << bits);
    if (coeff == value.coeff) return value;
    ConstIntBound bound = parent_->const_int_bound(op->value);
    if (CastKeepsValue(bound->min_value, bound->max_value, op->value.ty(), to)) return value;
    return Entry(coeff, value.base);
  }

  Entry Dispatch_(const IntImmObj* op) final {
    if (auto value = op->value.as<int64_t>(); value.has_value()) return Entry(0, *value);
    return Everything();
  }

  Entry Dispatch_(const prim::AddObj* op) final {
    Entry a = Dispatch(op->a);
    Entry b = Dispatch(op->b);
    int64_t coeff = std::gcd(a.coeff, b.coeff);
    return Entry(coeff, a.base + b.base);
  }

  Entry Dispatch_(const prim::SubObj* op) final {
    Entry a = Dispatch(op->a);
    Entry b = Dispatch(op->b);
    int64_t coeff = std::gcd(a.coeff, b.coeff);
    return Entry(coeff, a.base - b.base);
  }

  Entry Dispatch_(const prim::MulObj* op) final {
    Entry a = Dispatch(op->a);
    Entry b = Dispatch(op->b);
    // Simplification rule, x, y, z are in Z
    // (p x + n) (q y + m)
    // -> pq xy + pm x + qn y + mn
    // -> pq z + pm x + qn y + mn
    int64_t pq = a.coeff * b.coeff;
    int64_t pm = a.coeff * b.base;
    int64_t qn = a.base * b.coeff;
    int64_t coeff = std::gcd(pq, std::gcd(pm, qn));
    return Entry(coeff, a.base * b.base);
  }

  Entry DivByConst(const PrimExpr& lhs, int64_t val, bool round_down) {
    Entry a = Dispatch(lhs);
    TVM_FFI_ICHECK_NE(val, 0);
    if (a.coeff % val == 0) {
      if (a.base == 0) {
        // a c x  / c -> a x
        return Entry(std::abs(a.coeff / val), 0);
      }
      // positive division have a clear rounding mode.
      // Only handle case where we clearly know we need to round down.
      if (a.base > 0 && val > 0 && (round_down || parent_->CanProveGreaterEqual(lhs, 0))) {
        return Entry(a.coeff / val, a.base / val);
      }
    }
    return Everything();
  }

  Entry Dispatch_(const prim::DivObj* op) final {
    Entry b = Dispatch(op->b);
    if (b.is_const()) {
      return DivByConst(op->a, b.base, false);
    }
    return Everything();
  }

  Entry Dispatch_(const prim::FloorDivObj* op) final {
    Entry b = Dispatch(op->b);
    if (b.is_const()) {
      return DivByConst(op->a, b.base, true);
    }
    return Everything();
  }

  Entry Dispatch_(const prim::MinObj* op) final {
    Entry a = Dispatch(op->a);
    Entry b = Dispatch(op->b);
    return Union(a, b);
  }

  Entry Dispatch_(const prim::MaxObj* op) final {
    Entry a = Dispatch(op->a);
    Entry b = Dispatch(op->b);
    return Union(a, b);
  }

  Entry Dispatch_(const prim::SelectObj* op) final {
    Entry a = Dispatch(op->true_value);
    Entry b = Dispatch(op->false_value);
    return Union(a, b);
  }

  Entry ModByConst(const PrimExpr& lhs, int64_t val, bool round_down) {
    Entry a = Dispatch(lhs);
    TVM_FFI_ICHECK_NE(val, 0);
    int64_t coeff = std::gcd(a.coeff, val);
    if (a.base % coeff == 0 ||
        (a.base > 0 && (round_down || parent_->CanProveGreaterEqual(lhs, 0)))) {
      return Entry(coeff, a.base % coeff);
    }
    return Everything();
  }

  Entry Dispatch_(const prim::FloorModObj* op) final {
    Entry b = Dispatch(op->b);
    if (b.is_const()) {
      return ModByConst(op->a, b.base, true);
    }
    return Everything();
  }

  Entry Dispatch_(const prim::ModObj* op) final {
    Entry b = Dispatch(op->b);
    if (b.is_const()) {
      return ModByConst(op->a, b.base, false);
    }
    return Everything();
  }

  Entry Dispatch_(const VarObj* op) final {
    Var v = ffi::GetRef<Var>(op);
    auto persistent = var_map_.find(v);
    Entry result = persistent != var_map_.end() ? persistent->second : Everything();
    const auto& facts = detail::TempConstraintScope::Query(parent_);
    for (auto it = facts.rbegin(); it != facts.rend(); ++it) {
      if (const auto* binding = it->as<BindingConstraintObj>();
          binding && binding->var.same_as(v)) {
        PrimExpr value = binding->value;
        result = Dispatch(value);
        break;
      }
    }
    // Intersect temporary facts into the query result, leaving retained residues
    // unchanged when the enclosing branch scope exits.
    for (const Constraint& fact : detail::TempConstraintScope::Query(parent_)) {
      const auto* condition = fact.as<PredicateConstraintObj>();
      if (!condition) continue;
      const PrimExpr& predicate = condition->condition;
      if (auto fact = DetectPredicate(predicate); fact && fact->first.same_as(v)) {
        result = Intersect(result, fact->second);
      }
    }
    return result;
  }

  Entry Dispatch_(const prim::LShiftObj* op) final {
    Entry a = Dispatch(op->a);
    Entry b = Dispatch(op->b);
    if (b.is_const()) {
      return Entry(a.coeff << b.base, a.base << b.base);
    }
    return Everything();
  }

  Entry Dispatch_(const prim::RShiftObj* op) final {
    Entry b = Dispatch(op->b);
    // a c x  / c -> a x
    if (b.is_const()) {
      return DivByConst(op->a, static_cast<int64_t>(1) << b.base, true);
    }
    return Everything();
  }

  Entry Dispatch_(const prim::BitwiseAndObj* op) final {
    Entry b = Dispatch(op->b);
    if (b.is_const() && b.base >= 0 && b.base < std::numeric_limits<int64_t>::max()) {
      int shift;
      if (IsPowerOfTwoInt(IntImm::Int64(b.base + 1), &shift)) {
        return ModByConst(op->a, static_cast<int64_t>(1) << shift, true);
      }
    }
    return Everything();
  }

  void Reset() { var_map_.clear(); }
  void CopyFrom(const Impl& other) { var_map_ = other.var_map_; }

 private:
  /*! \brief pointer to parent. */
  AnalyzerObj* parent_{nullptr};
  // internal variable map
  std::unordered_map<Var, Entry> var_map_;
  /*!
   * \brief Refine var by intersecting entry with var's current set.
   * \param var The variable.
   * \param entry The entry to be updated.
   */
  void UpdateByIntersect(const Var& var, Entry entry) {
    Entry old = Everything();
    auto it = var_map_.find(var);
    if (it != var_map_.end()) {
      old = it->second;
    }
    var_map_[var] = Intersect(old, entry);
  }
  /*!
   * \brief Create union of two sets.
   * \param a The left operand.
   * \param b the right operand.
   */
  static Entry Union(Entry a, Entry b) {
    // {ax + y} \cup {bz + h} => {gcd(a, b) x + {y or h}}
    int64_t coeff = std::gcd(a.coeff, b.coeff);
    if (coeff == 0) {
      if (a.base == b.base) return a;
      return Everything();
    }
    int64_t base0 = a.base % coeff;
    int64_t base1 = b.base % coeff;
    if (base0 == base1) {
      return Entry(coeff, base0);
    } else {
      return Entry(std::gcd(std::gcd(base0, base1), coeff), base0);
    }
  }

  /*!
   * \brief Create interect of two sets.
   * \param a The left operand.
   * \param b the right operand.
   */
  static Entry Intersect(Entry a, Entry b) {
    // A repeated equality may refine an already constant variable. Avoid the
    // zero gcd in the general congruence formula for two singleton sets.
    if (a.is_const() && b.is_const()) return a.base == b.base ? a : Everything();
    int64_t x, y;
    int64_t c1 = a.coeff, b1 = a.base, c2 = b.coeff, b2 = b.base;
    // z = c1 * p + b1
    // z = c2 * q + b2
    // c1 * x + c2 * y = gcd(c1, c2)
    // -> c1 * p - c2 * q = b2 - b1
    // -> p = (b2 - b1) / gcd * x
    // -> q = (b2 - b1) / gcd * (-y)
    // -> z = LCM(x, y) * k + (c1 * p + b1)
    int64_t gcd = ExtendedEuclidean(c1, c2, &x, &y);
    int64_t v = b2 - b1;
    if (v % gcd == 0) {
      x = v / gcd * x;
      y = v / gcd * (-y);
      int64_t coeff = c1 / gcd * c2;
      return Entry(coeff, x * c1 + b1);
    } else {
      return Nothing();
    }
  }
  /*!
   * \brief return everything dtype can represent.
   * \return Bound that represent everything dtype can represent.
   */
  static Entry Everything() { return Entry(1, 0); }
  /*!
   * \brief return an empty set
   * \return Bound that represent everything dtype can represent.
   */
  static Entry Nothing() { return Entry(0, 1); }
};

ModularSet ModularSetAnalyzer::operator()(const PrimExpr& expr) {
  detail::TempConstraintScope query(impl_->owner());
  Entry ret = impl_->Dispatch(expr);
  return ModularSet(ret.coeff, ret.base);
}

void ModularSetAnalyzer::IngestBinding(const Var& var, const PrimExpr& expr) {
  impl_->SetBinding(var, (*this)(expr), true);
}

void ModularSetAnalyzer::IngestPredicate(const PrimExpr& constraint) {
  impl_->AddPredicate(constraint);
}

ModularSetAnalyzer::ModularSetAnalyzer(AnalyzerObj* parent)
    : impl_(std::make_unique<Impl>(parent)) {}

ModularSetAnalyzer::~ModularSetAnalyzer() = default;

void ModularSetAnalyzer::Reset() {
  // Binding residues and predicate intersections must be cleared together.
  impl_->Reset();
}

void ModularSetAnalyzer::CopyFrom(const ModularSetAnalyzer& other) {
  impl_->CopyFrom(*other.impl_);
}

}  // namespace sym
}  // namespace tvm
