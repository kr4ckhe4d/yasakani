// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Extra CUDA runtime pieces the Qwen4 engine uses, for the HIP port (force-included after cuda_runtime.h).
// - cudaLaunchKernelEx with Programmatic Dependent Launch: AMD has no PDL, so the attributes are ignored and the kernel is
//   launched in stream order (griddepcontrol.wait / launch_dependents become no-ops, see YSKN_PDL_* below).
// - cudaEventRecordWithFlags / cudaEventRecordExternal (graph-captured events).
#pragma once
#include <hip/hip_runtime.h>
#include "cuda_fp4.h"

#define cudaEventRecordExternal hipEventRecordExternal
#define cudaEventRecordWithFlags hipEventRecordWithFlags
#define cudaSharedmemCarveoutMaxShared 100
#define cudaLaunchCooperativeKernel hipLaunchCooperativeKernel

enum cudaLaunchAttributeID {
  cudaLaunchAttributeProgrammaticStreamSerialization = 1,
  cudaLaunchAttributeProgrammaticEvent = 2,
};
union cudaLaunchAttributeValue {
  int programmaticStreamSerializationAllowed;
  char pad[64];
};
struct cudaLaunchAttribute {
  cudaLaunchAttributeID id;
  cudaLaunchAttributeValue val;
};
struct cudaLaunchConfig_t {
  dim3 gridDim;
  dim3 blockDim;
  size_t dynamicSmemBytes;
  hipStream_t stream;
  cudaLaunchAttribute* attrs;
  unsigned numAttrs;
};

template <typename... KArgs, typename... Args>
static inline hipError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* cfg, void (*kernel)(KArgs...), Args&&... args) {
  hipLaunchKernelGGL(kernel, cfg->gridDim, cfg->blockDim, static_cast<unsigned>(cfg->dynamicSmemBytes), cfg->stream,
                     static_cast<KArgs>(args)...);
  return hipGetLastError();
}

// PTX griddepcontrol has no AMD equivalent: stream order already serialises the kernels.
#define YSKN_PDL_WAIT() do {} while (0)
#define YSKN_PDL_LAUNCH() do {} while (0)
#include "q4_hip_mma.h"
