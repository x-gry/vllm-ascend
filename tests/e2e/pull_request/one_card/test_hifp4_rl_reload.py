#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Real-device layout round trips; run on an NPU with HiFP4 CANN operators."""

import importlib

import pytest
import torch


@pytest.fixture
def npu_runtime():
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU hardware is required")
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

    if get_ascend_device_type() != AscendDeviceType.A6:
        pytest.skip("HiFP4 reload requires Ascend A6")
    pytest.importorskip("cann_ops_nn.ops")
    return torch_npu


def test_real_nd_nz_round_trip(npu_runtime):
    original = torch.arange(128 * 64).reshape(128, 64).to(torch.uint8).npu()
    packed = npu_runtime.npu_format_cast(original, 29)
    assert npu_runtime.get_npu_format(packed) == 29
    restored = npu_runtime.npu_format_cast(packed, 2)
    assert npu_runtime.get_npu_format(restored) == 2
    assert torch.equal(restored.cpu(), original.cpu())


@pytest.mark.parametrize(
    "relative,prefix",
    [
        ("w4a8.w4a8_hif4_mxfp8", "AscendW4A8HIF4MXFP8Dynamic"),
        ("w4a4.w4a4_hif4", "AscendW4A4HiF4Dynamic"),
    ],
)
@pytest.mark.parametrize("kind", ["LinearMethod", "FusedMoEMethod"])
def test_real_reload_round_trip(npu_runtime, relative, prefix, kind):
    module = importlib.import_module("vllm_ascend.quantization.methods." + relative)
    cls = getattr(module, prefix + kind)
    scheme = cls.__new__(cls)
    layer = torch.nn.Module()
    shapes = {"weight": (64, 128)}
    if kind == "FusedMoEMethod":
        shapes = {"w13_weight": (2, 128, 128), "w2_weight": (2, 128, 64)}
    for cycle in range(3):
        expected = {}
        for name, shape in shapes.items():
            source = torch.randn(shape, dtype=torch.bfloat16, device="npu")
            if source.ndim == 3:
                pairs = [torch.ops.cann_ops_nn.dynamic_hi_f4_quant(w, axis=-1) for w in source.unbind()]
                packed, scale = (torch.stack(items) for items in zip(*pairs, strict=True))
            else:
                packed, scale = torch.ops.cann_ops_nn.dynamic_hi_f4_quant(source, axis=-1)
            values = {name: packed, name + "_scale": scale.reshape(*shape[:-1], shape[-1] // 64)}
            for key, value in values.items():
                expected[key] = value.cpu().clone()
                if cycle == 0:
                    setattr(layer, key, torch.nn.Parameter(value, requires_grad=False))
                else:
                    getattr(layer, key).data = value
        identities = {name: id(value) for name, value in layer.named_parameters()}
        scheme.process_weights_after_loading(layer)
        scheme.process_weights_after_loading(layer)
        if relative.startswith("w4a8") and kind == "FusedMoEMethod":
            assert npu_runtime.get_npu_format(layer.w13_weight) == 29
        scheme.restore_weights_for_rl_loading(layer)
        scheme.restore_weights_for_rl_loading(layer)
        for name, original in expected.items():
            actual = getattr(layer, name)
            assert id(actual) == identities[name]
            assert actual.shape == original.shape
            assert actual.dtype == original.dtype
            assert torch.equal(actual.cpu(), original)
        if relative.startswith("w4a8"):
            weight = layer.weight if kind == "LinearMethod" else layer.w13_weight
            assert npu_runtime.get_npu_format(weight) == 2
