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

// One context-independent library per embedded image. The launch sites resolve
// CUfunctions in the calling thread's current context, including after a device switch.
#include <cuda.h>
#include <stddef.h>
#include <tvm/ffi/c_api.h>

// Keep the image at offset zero in its own section, independent of the host
// emitter's constants. A hidden reference also avoids a GOT indirection in ORC.
__asm__(
    ".pushsection .rodata.tirx_cuda_image,\"a\",%progbits\n.balign 64\n"
    ".hidden tirx_cuda_image\n.globl tirx_cuda_image\ntirx_cuda_image:\n"
    ".incbin \"device.cubin\"\n.popsection\n");
extern const unsigned char tirx_cuda_image[] __attribute__((visibility("hidden")));

// LowerCUDAHostLaunch emits these stores and constants for C and LLVM alike.
// Fail the build if the toolkit does not match the Linux LP64 layout.
#define CHECK_OFFSET(field, offset) \
  _Static_assert(offsetof(CUlaunchConfig, field) == offset, "Unexpected CUlaunchConfig." #field)
CHECK_OFFSET(gridDimX, 0);
CHECK_OFFSET(gridDimY, 4);
CHECK_OFFSET(gridDimZ, 8);
CHECK_OFFSET(blockDimX, 12);
CHECK_OFFSET(blockDimY, 16);
CHECK_OFFSET(blockDimZ, 20);
CHECK_OFFSET(sharedMemBytes, 24);
CHECK_OFFSET(hStream, 32);
CHECK_OFFSET(attrs, 40);
CHECK_OFFSET(numAttrs, 48);
_Static_assert(sizeof(CUlaunchConfig) == 56 && _Alignof(CUlaunchConfig) <= 8, "CUlaunchConfig");
_Static_assert(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES == 1 &&
                   CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES == 8 &&
                   CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK == 8 &&
                   CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN == 97,
               "Unexpected CUDA attribute values");

static void* library;

static int load_library(void** out) {
  CUlibrary handle;
  CUresult status = cuLibraryLoadData(&handle, tirx_cuda_image, NULL, NULL, 0, NULL, NULL, 0);
  if (status != CUDA_SUCCESS) {
    const char* message = NULL;
    cuGetErrorString(status, &message);
    const char* parts[] = {"cuLibraryLoadData: ", message ? message : "unknown CUDA error"};
    TVMFFIErrorSetRaisedFromCStrParts("RuntimeError", parts, 2);
    return -1;
  }
  *out = handle;
  return 0;
}

__attribute__((visibility("hidden"))) void* tirx_cuda_library(void) {
  if (TVMFFIHandleInitOnce(&library, load_library) != 0) return NULL;
  return library;
}

__attribute__((destructor)) static void unload_library(void) {
  if (library != NULL) cuLibraryUnload((CUlibrary)library);
}
