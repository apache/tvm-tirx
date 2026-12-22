# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
import numpy as np
import pytest
import tvm_ffi

import tvm_tirx
import tvm_tirx.testing
from tvm_tirx.testing import env


@pytest.mark.gpu
@pytest.mark.skipif(not env.has_metal(), reason="need metal")
def test_metal_staging_pool_overflow_preserves_data():
    dev = tvm_tirx.metal()
    cpu = tvm_tirx.cpu()
    copy_from_to = tvm_ffi.get_global_func("runtime.TensorCopyFromTo")

    # Exceed StagingBufferPool::kMaxStagingBuffers (64) without an explicit sync.
    num_tensors = 128
    n_elems = 262144  # 1 MiB per tensor
    host = [
        tvm_tirx.runtime.tensor(np.full((n_elems,), np.uint32(0xA5000000 + i), dtype="uint32"), cpu)
        for i in range(num_tensors)
    ]
    gpu = [tvm_tirx.runtime.empty((n_elems,), "uint32", dev) for _ in range(num_tensors)]

    for i in range(num_tensors):
        copy_from_to(host[i], gpu[i])
    dev.sync()

    for i in range(num_tensors):
        got = gpu[i].numpy()
        exp = np.uint32(0xA5000000 + i)
        assert np.all(got == exp), (
            f"tensor {i} corrupted: got {hex(int(got[0]))}, expected {hex(int(exp))}"
        )


if __name__ == "__main__":
    tvm_tirx.testing.main()
