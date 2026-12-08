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

/*
 * Axis definitions, attributes, fusers, and registrations.
 */
#include <tvm/ffi/extra/serialization.h>
#include <tvm/ffi/reflection/enum_def.h>

#include <mutex>

#include "utils.h"

namespace tvm {
namespace tirx {
namespace refl = tvm::ffi::reflection;

/**************** Axis ****************/
ffi::ObjectPtr<ffi::Object> CreateAxis(const std::string& name) {
  auto axis = Axis::Get(name);
  return ffi::detail::ObjectUnsafe::ObjectPtrFromObjectRef<ffi::Object>(axis);
}

const ffi::EnumState& AxisEnumState() {
  static refl::TypeAttrColumn state_column(ffi::type_attr::kEnumState);
  static ffi::EnumState state =
      ffi::Any(state_column[AxisObj::_GetOrAllocRuntimeTypeIndex()]).as_or_throw<ffi::EnumState>();
  return state;
}

template <typename T>
ffi::Optional<T> AxisAttr(const AxisObj* axis, const char* key) {
  const ffi::EnumState& state = AxisEnumState();
  auto column = state->attrs.Get(ffi::String(key));
  if (!column) return std::nullopt;
  auto value = column.value().Get(ffi::GetRef<Axis>(axis));
  if (!value) return std::nullopt;
  return value.value().cast<T>();
}

ffi::Optional<ffi::String> AxisObj::GetBackend() const {
  return AxisAttr<ffi::String>(this, "backend");
}

ffi::Optional<ThreadScope> AxisObj::GetScope() const {
  return AxisAttr<ThreadScope>(this, "scope");
}

ffi::Optional<ThreadScope> AxisObj::GetSubscope() const {
  return AxisAttr<ThreadScope>(this, "subscope");
}

ffi::Optional<FAxisFuser> AxisObj::GetFuser() const { return AxisAttr<FAxisFuser>(this, "fuser"); }

TVM_FFI_STATIC_INIT_BLOCK() {
  refl::ObjectDef<AxisObj>(refl::init(false));
  refl::TypeAttrDef<AxisObj>()
      .def(tvm::ffi::type_attr::kDataToJson.name,
           [](const AxisObj* node) -> ffi::String { return node->_str_index; })
      .def(tvm::ffi::type_attr::kDataFromJson.name,
           [](const ffi::String& name) -> Axis { return Axis::Get(name); });

  refl::GlobalDef()
      .def("tirx.AxisIsThreadAxis", [](Axis axis) { return axis->IsThreadAxis(); })
      .def("tirx.AxisIsMemoryAxis", [](Axis axis) { return axis->IsMemoryAxis(); })
      .def("tirx.AxisGetBackend", [](Axis axis) { return axis->GetBackend(); })
      .def("tirx.AxisGetScope", [](Axis axis) { return axis->GetScope(); })
      .def("tirx.AxisGetSubscope", [](Axis axis) { return axis->GetSubscope(); })
      .def("tirx.AxisGet", [](ffi::String name) -> Axis { return Axis::Get(name); });
}

// Looks axes up by name and registers unknown names on first use. Passes may call Axis::Get on
// several threads at once, so the lookup and the registration happen under one lock.
class AxisRegistry {
 public:
  static AxisRegistry* Global() {
    static auto* registry = new AxisRegistry();
    return registry;
  }

  Axis GetOrCreate(const ffi::String& name) {
    std::lock_guard<std::mutex> lock(mutex_);
    const ffi::EnumState& state = AxisEnumState();
    auto existing = state->indexes.Get(ffi::Any(name));
    if (!existing) {
      refl::EnumDef<AxisObj>(name.c_str());
      existing = state->indexes.Get(ffi::Any(name));
    }
    return existing.value().as_or_throw<Axis>();
  }

 private:
  std::mutex mutex_;
};

// Axis
Axis Axis::Get(const ffi::String& name) { return AxisRegistry::Global()->GetOrCreate(name); }

TVM_FFI_STATIC_INIT_BLOCK() { refl::EnumDef<AxisObj>("m").set_attr("thread", false); }
}  // namespace tirx
}  // namespace tvm
