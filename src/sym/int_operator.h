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
 * \file int_operator.h
 * \brief Additional useful operators for integer.
 */
#ifndef TVM_SYM_INT_OPERATOR_H_
#define TVM_SYM_INT_OPERATOR_H_

#include <tvm/ffi/big_int.h>
#include <tvm/ir/prim/const_fold.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/sym/analyzer.h>

#include <limits>
#include <numeric>
#include <utility>

#include "../ir/prim/int_operator.h"

namespace tvm {
namespace sym {

/*!
 * \brief Check if an integer op with operand x, y will overflow.
 * \param x The left operand.
 * \param y The left operand.
 * \param min_value The minimum value of the domain.
 * \param max_value The maximum value of the domain.
 * \return Whether overflow can happen.
 * \tparam Op The integer operator.
 */
template <typename Op>
inline bool WillOverflow(int64_t x, int64_t y, int64_t min_value, int64_t max_value) {
  return false;
}

template <>
inline bool WillOverflow<prim::AddObj>(int64_t x, int64_t y, int64_t min_value, int64_t max_value) {
  if ((y > 0) && (x > max_value - y)) return true;
  if ((y < 0) && (x < min_value - y)) return true;
  return false;
}

template <>
inline bool WillOverflow<prim::SubObj>(int64_t x, int64_t y, int64_t min_value, int64_t max_value) {
  if ((y > 0) && (x < min_value + y)) return true;
  if ((y < 0) && (x > max_value + y)) return true;
  return false;
}

template <>
inline bool WillOverflow<prim::MulObj>(int64_t x, int64_t y, int64_t min_value, int64_t max_value) {
  if (y == 0) return false;
  if (y > 0) {
    if (x < min_value / y) return true;
    if (x > max_value / y) return true;
  } else {
    if (y == -1 && x == std::numeric_limits<int64_t>::min()) return true;
    if (x > min_value / y) return true;
    if (x < max_value / y) return true;
  }
  return false;
}

template <>
inline bool WillOverflow<prim::ModObj>(int64_t x, int64_t y, int64_t min_value, int64_t max_value) {
  return y == 0;
}

using prim::detail::floordiv;
using prim::detail::floormod;
using prim::detail::truncdiv;
using prim::detail::truncmod;

/*!
 * \brief Take GCD of a and b.
 * \param a The first operand.
 * \param b The second operand.
 * \return The result.
 */
inline ffi::BigInt ZeroAwareGCD(ffi::BigInt a, ffi::BigInt b) {
  auto a_int64 = a.as<int64_t>();
  auto b_int64 = b.as<int64_t>();
  // std::gcd requires both absolute values to be representable as int64_t.
  if (a_int64.has_value() && b_int64.has_value() &&
      *a_int64 != std::numeric_limits<int64_t>::min() &&
      *b_int64 != std::numeric_limits<int64_t>::min()) {
    return std::gcd(*a_int64, *b_int64);
  }
  if (a < 0) a = -a;
  if (b < 0) b = -b;
  if (a < b) std::swap(a, b);
  if (b == 0) return a;
  // perform GCD (greatest common divisor)
  // ax + by = gcd(a, b) z if a != 0, b != 0
  while (a % b != 0) {
    a = a % b;
    std::swap(a, b);
  }
  return b;
}

/*!
 * \brief Whether a cast between integer types keeps every value in [lower, upper].
 * \param lower The lower bound of the value, or ConstIntBound::kNegInf.
 * \param upper The upper bound of the value, or ConstIntBound::kPosInf.
 * \param from The source type.
 * \param to The target type.
 * \return Whether no value changes. Always true if one of the types is no integer type.
 */
inline bool CastKeepsValue(int64_t lower, int64_t upper, PrimType from, PrimType to) {
  bool to_index = to.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt);
  if (!to_index && !to.MatchesCode(DLDataTypeCode::kDLBool)) return true;
  if (!from.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt)) return true;
  // The caller asserts that indices do not wrap around.
  if (to_index && AllowUIntAsIndex::Enabled()) return true;
  // Every value is in the range of the source type, and an infinite bound says no more than that.
  from = from.WithLanes(1);
  to = to.WithLanes(1);
  ffi::BigInt min_value = prim::min_value(from).as_or_throw<IntImm>()->value;
  ffi::BigInt max_value = prim::max_value(from).as_or_throw<IntImm>()->value;
  if (lower != ConstIntBound::kNegInf && lower > min_value) min_value = lower;
  if (upper != ConstIntBound::kPosInf && upper < max_value) max_value = upper;
  return prim::detail::IsRepresentable(min_value, to) &&
         prim::detail::IsRepresentable(max_value, to);
}

}  // namespace sym
}  // namespace tvm
#endif  // TVM_SYM_INT_OPERATOR_H_
