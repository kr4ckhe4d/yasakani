// SPDX-License-Identifier: Apache-2.0
// CUDA -> HIP shim: <cooperative_groups.h> (grid_group, this_grid().sync(); the kernel must be launched cooperatively).
#pragma once
#include <hip/hip_cooperative_groups.h>
