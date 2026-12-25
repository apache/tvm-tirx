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
 * \file dtype_conversion.cc
 * \brief Header file of data type conversion routines.
 */
#include "dtype_conversion.h"

#include <tvm/tirx/op/memory.h>

#include <cmath>

namespace tvm {
namespace tirx {
using namespace tvm::prim;

PrimExpr ReinterpretAsUInt(PrimExpr value) {
  return tirx::reinterpret(GetStorageUIntDType(value.ty()), value);
}

PrimType GetStorageUIntDType(PrimType dtype) {
  if (dtype.IsScalableVector()) {
    return PrimType::ScalableVector(DLDataTypeCode::kDLUInt, dtype.bits(), dtype.VScaleFactor());
  }
  return PrimType::UInt(dtype.bits(), dtype.lanes());
}

namespace {

PrimExpr DecodeFiniteFP8(PrimExpr raw, const FloatConfig& fp, PrimType target) {
  // Widen before shifting so C integer promotions cannot leak the sign into the exponent.
  PrimType u32 = raw.ty().WithBits(32);
  PrimType f32 = u32.WithCode(kDLFloat);
  PrimExpr bits = cast(raw, u32);
  PrimExpr magnitude = bits & 0x7f;
  PrimExpr sign = (bits & 0x80) << 24;
  PrimExpr normal = (magnitude << (23 - fp.mantissa)) + ((127 - fp.bias) << 23);
  PrimExpr subnormal =
      cast(magnitude, f32) * MakeConst(f32, std::ldexp(1.0, 1 - fp.bias - fp.mantissa));
  PrimExpr value = Select(magnitude < (1 << fp.mantissa), ReinterpretAsUInt(subnormal), normal);
  PrimExpr nan =
      fp.nan_style == FloatConfig::NaNStyle::kNegativeZero ? bits == 0x80 : magnitude == 0x7f;
  return cast(tirx::reinterpret(f32, Select(nan, MakeConst(u32, 0x7fc00000), value | sign)),
              target);
}

PrimExpr EncodeFiniteFP8(PrimExpr input, const FloatConfig& fp, PrimType target) {
  PrimType f32 = input.ty().WithBits(32);
  PrimExpr bits = ReinterpretAsUInt(cast(input, f32));
  PrimType u32 = bits.ty();
  PrimExpr sign = (bits >> 24) & 0x80;
  PrimExpr magnitude = bits & 0x7fffffff;
  int shift = 23 - fp.mantissa;
  PrimExpr rounded = magnitude + ((1 << (shift - 1)) - 1) + ((magnitude >> shift) & 1);
  PrimExpr normal = (rounded >> shift) - ((127 - fp.bias) << fp.mantissa);
  // At this offset one float32 ULP is one FP8 subnormal step. The addition
  // rounds to nearest even, including carry into the smallest normal.
  int offset_exponent = 1 - fp.bias + shift;
  PrimExpr offset = MakeConst(f32, std::ldexp(1.0, offset_exponent));
  // Reinterpreting a literal would make CUDA codegen take its address.
  PrimExpr offset_bits = MakeConst(u32, (127 + offset_exponent) << 23);
  PrimExpr subnormal = ReinterpretAsUInt(tirx::reinterpret(f32, magnitude) + offset) - offset_bits;
  PrimExpr value = Select(magnitude < ((128 - fp.bias) << 23), subnormal, normal);
  PrimExpr result = value | sign;
  if (fp.nan_style == FloatConfig::NaNStyle::kNegativeZero) {
    // Both zeros map to 0. Overflow, infinities and NaNs map to the sole NaN.
    result = Select(value == 0, value, result);
    result = Select(value >= 0x80, MakeConst(u32, 0x80), result);
  } else {
    result = Select(value >= 0x7f, MakeConst(u32, 0x7f), value) | sign;
  }
  return tirx::reinterpret(target, cast(result, GetStorageUIntDType(target)));
}

}  // namespace

PrimExpr DTypeConversion(PrimExpr src_value, PrimType tgt_dtype, RoundingMode round_mode) {
  PrimType src_dtype = src_value.ty();
  // Step 1: check dtype
  // The lanes of src dtype and target dtype must match.
  TVM_FFI_ICHECK_EQ(src_dtype->dtype.lanes, tgt_dtype->dtype.lanes)
      << "The lanes for data type for source value must matches the target datatype.";
  auto is_floating_point = [](PrimType dtype) {
    return dtype.MatchesCode(DLDataTypeCode::kDLFloat, DLDataTypeCode::kDLBfloat,
                             DLDataTypeCode::kDLFloat8_e3m4, DLDataTypeCode::kDLFloat8_e4m3,
                             DLDataTypeCode::kDLFloat8_e4m3b11fnuz,
                             DLDataTypeCode::kDLFloat8_e4m3fn, DLDataTypeCode::kDLFloat8_e4m3fnuz,
                             DLDataTypeCode::kDLFloat8_e5m2, DLDataTypeCode::kDLFloat8_e5m2fnuz,
                             DLDataTypeCode::kDLFloat8_e8m0fnu, DLDataTypeCode::kDLFloat6_e2m3fn,
                             DLDataTypeCode::kDLFloat6_e3m2fn, DLDataTypeCode::kDLFloat4_e2m1fn);
  };
  // Both source dtype and target dtype should be floating point.
  TVM_FFI_ICHECK(is_floating_point(src_dtype) && is_floating_point(tgt_dtype));
  FloatConfig src_fp = FloatConfig::FromDataType(src_dtype),
              tgt_fp = FloatConfig::FromDataType(tgt_dtype);
  if (src_dtype.MatchesCode(kDLFloat8_e4m3fn, kDLFloat8_e4m3fnuz, kDLFloat8_e5m2fnuz) &&
      tgt_dtype.code() == kDLFloat) {
    return DecodeFiniteFP8(ReinterpretAsUInt(src_value), src_fp, tgt_dtype);
  }
  if (tgt_dtype.MatchesCode(kDLFloat8_e4m3fn, kDLFloat8_e4m3fnuz, kDLFloat8_e5m2fnuz) &&
      src_dtype.code() == kDLFloat && src_dtype.bits() <= 32) {
    TVM_FFI_ICHECK(round_mode == RoundingMode::kHalfToEven);
    return EncodeFiniteFP8(src_value, tgt_fp, tgt_dtype);
  }
  int exponent_delta = tgt_fp.exponent - src_fp.exponent;
  int bias_delta = tgt_fp.bias - src_fp.bias;
  int mantissa_delta = tgt_fp.mantissa - src_fp.mantissa;
  PrimType src_uint = GetStorageUIntDType(src_dtype), tgt_uint = GetStorageUIntDType(tgt_dtype);
  PrimExpr src_uint_value = ReinterpretAsUInt(src_value);
  if (mantissa_delta < 0) {
    // use rounding
    TVM_FFI_ICHECK(round_mode == RoundingMode::kHalfToEven)
        << "Currently we only support HalfToEven rounding mode.";
    PrimExpr rounding_bias = ((src_uint_value >> (-mantissa_delta)) & 1) +
                             MakeConst(src_uint, (int64_t(1) << (-mantissa_delta - 1)) - 1);
    src_uint_value = src_uint_value + rounding_bias;
  }
  if (exponent_delta == 0) {
    // number of exponent bits exactly matches
    PrimExpr ret = src_uint_value;
    if (mantissa_delta >= 0) {
      ret = cast(ret, tgt_uint) << mantissa_delta;
    } else {  // mantissa_delta < 0
      ret = cast(ret >> (-mantissa_delta), tgt_uint);
    }
    if (bias_delta > 0) {
      ret = ret + (MakeConst(tgt_uint, bias_delta) << tgt_fp.mantissa);
    } else if (bias_delta < 0) {
      ret = ret - (MakeConst(tgt_uint, -bias_delta) << tgt_fp.mantissa);
    }
    return tirx::reinterpret(tgt_dtype, ret);
  } else {
    // number of exponent bits mismatch.
    PrimExpr ret_mantissa =
        (mantissa_delta >= 0 ? (cast(src_uint_value, tgt_uint) << mantissa_delta)
                             : (cast(src_uint_value >> (-mantissa_delta), tgt_uint))) &
        MakeConst(tgt_uint, (int64_t(1) << (tgt_fp.mantissa)) - 1);
    PrimExpr exponent_before_delta = ((src_uint_value << 1) >> (src_fp.mantissa + 1));
    PrimExpr ret_sign = cast((src_uint_value >> (src_fp.mantissa + src_fp.exponent)), tgt_uint)
                        << (tgt_fp.mantissa + tgt_fp.exponent);
    if (bias_delta >= 0) {
      PrimExpr ret_exponent =
          (bias_delta > 0) ? (cast(exponent_before_delta + bias_delta, tgt_uint) << tgt_fp.mantissa)
                           : (cast(exponent_before_delta, tgt_uint) << tgt_fp.mantissa);
      return tirx::reinterpret(tgt_dtype, ret_mantissa | ret_exponent | ret_sign);
    } else {  // bias_delta < 0
      PrimExpr round_to_zero = exponent_before_delta < (-bias_delta);
      PrimExpr ret_exponent = cast(exponent_before_delta - (-bias_delta), tgt_uint)
                              << tgt_fp.mantissa;
      // MakeConst can handle both vector and scalar types.
      return tirx::reinterpret(tgt_dtype, if_then_else(round_to_zero, MakeConst(tgt_uint, 0),
                                                       ret_mantissa | ret_exponent | ret_sign));
    }
  }
}

}  // namespace tirx
}  // namespace tvm
