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

"""CPU layout tests without importing NPU/vLLM runtime dependencies."""

import __future__

import ast
import unittest
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

# Shared attribute names used by veRL to discover reload state on model layers.
HIFP4_ORIGINAL_SHAPES_ATTR = "_hifp4_original_shapes"
HIFP4_TRANSFORMED_ATTR = "_hifp4_transformed"


ROOT = Path(__file__).resolve().parents[4]
SCHEMES = (
    ("w4a8/w4a8_hif4_mxfp8.py", "AscendW4A8HIF4MXFP8Dynamic"),
    ("w4a4/w4a4_hif4.py", "AscendW4A4HiF4Dynamic"),
)


def load_layout_methods(relative):
    # Execute the real layout methods in isolation: importing the schemes would
    # require NPU libraries even though their packing operations are pure torch.
    path = ROOT / "vllm_ascend/quantization/methods" / relative
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "_repack_hif4_moe_weight",
            "_restore_hif4_moe_weight",
            "_preprocess_hif4_weight",
        ):
            nodes.append(node)
        elif isinstance(node, ast.ClassDef):
            methods = []
            for method in node.body:
                if not isinstance(method, ast.FunctionDef):
                    continue
                if method.name in ("process_weights_after_loading", "restore_weights_for_rl_loading"):
                    methods.append(method)
            if relative.startswith("w4a8") and "Linear" in node.name:
                for method in node.body:
                    if isinstance(method, ast.FunctionDef) and method.name == "apply":
                        methods.append(method)
            if methods:
                nodes.append(ast.ClassDef(name=node.name, bases=[], keywords=[], body=methods, decorator_list=[]))
    scope = {
        "torch": torch,
        "HIFP4_ORIGINAL_SHAPES_ATTR": HIFP4_ORIGINAL_SHAPES_ATTR,
        "HIFP4_TRANSFORMED_ATTR": HIFP4_TRANSFORMED_ATTR,
        "ACL_FORMAT_FRACTAL_NZ": 29,
        "torch_npu": SimpleNamespace(
            npu_format_cast=lambda t, fmt: t.clone(),
            npu_weight_quant_preprocess=lambda w, s, *args, **kw: (w, s, None, None),
        ),
        "get_ascend_device_type": lambda: "A6",
        "AscendDeviceType": SimpleNamespace(A6="A6"),
        "HIFP4_MOE_KPACKED_ATTR": "_hifp4_moe_kpacked_transpose",
        "PreparedLinearInput": type("PreparedLinearInput", (), {}),
        "_HIF4_PREPROCESS_DTYPES": (torch.float8_e4m3fn, torch.uint8, torch.float32),
        "ACT_SCALE_DTYPE": torch.uint8,
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), "exec"), scope)
    return scope


class TestHiFP4Reload(unittest.TestCase):
    def test_linear_and_moe_multiple_reload_cycles(self):
        for relative, prefix in SCHEMES:
            scope = load_layout_methods(relative)
            for kind in ("LinearMethod", "FusedMoEMethod"):
                with self.subTest(scheme=relative, kind=kind):
                    scheme = scope[prefix + kind]()
                    layer = torch.nn.Module()
                    shapes = {"weight": (6, 64), "weight_scale": (6, 2)}
                    if kind == "FusedMoEMethod":
                        shapes = {
                            "w13_weight": (2, 6, 64),
                            "w2_weight": (2, 8, 32),
                            "w13_weight_scale": (2, 6, 2),
                            "w2_weight_scale": (2, 8, 1),
                        }
                    for name, shape in shapes.items():
                        dtype = torch.float32 if name.endswith("scale") else torch.uint8
                        value = torch.arange(torch.tensor(shape).prod().item()).reshape(shape).to(dtype)
                        setattr(layer, name, torch.nn.Parameter(value, requires_grad=False))
                    identities = {name: id(getattr(layer, name)) for name in shapes}
                    scheme.restore_weights_for_rl_loading(layer)  # no-op before first process
                    original_shapes = None
                    for _ in range(3):
                        original = {name: getattr(layer, name).clone() for name in shapes}
                        scheme.process_weights_after_loading(layer)
                        if original_shapes is None:
                            original_shapes = dict(getattr(layer, HIFP4_ORIGINAL_SHAPES_ATTR))
                        inference = {name: getattr(layer, name).clone() for name in shapes}
                        strides = {name: getattr(layer, name).stride() for name in shapes}
                        scheme.process_weights_after_loading(layer)  # idempotent
                        for name in shapes:
                            self.assertTrue(torch.equal(getattr(layer, name), inference[name]))
                            self.assertEqual(getattr(layer, name).stride(), strides[name])
                        scheme.restore_weights_for_rl_loading(layer)
                        scheme.restore_weights_for_rl_loading(layer)  # idempotent
                        for name in shapes:
                            self.assertTrue(torch.equal(getattr(layer, name), original[name]))
                            self.assertEqual(id(getattr(layer, name)), identities[name])
                            getattr(layer, name).data = original[name] + 1
                        self.assertEqual(getattr(layer, HIFP4_ORIGINAL_SHAPES_ATTR), original_shapes)
                        self.assertFalse(getattr(layer, HIFP4_TRANSFORMED_ATTR))

    def test_w4a8_real_path_layout_with_mocked_npu(self):
        for transposed_preprocess in (True, False):
            for kind in ("LinearMethod", "FusedMoEMethod"):
                with self.subTest(kind=kind, transposed_preprocess=transposed_preprocess):
                    scope = load_layout_methods(SCHEMES[0][0])
                    cast = Mock(side_effect=lambda tensor, fmt: tensor.clone())

                    def preprocess(weight, scale, *args, transposed=transposed_preprocess, **kwargs):
                        if transposed:
                            return weight, scale, None, None
                        return weight.transpose(0, 1).contiguous(), scale.transpose(0, 1).contiguous(), None, None

                    native_preprocess = Mock(side_effect=preprocess)
                    scope.update(
                        ACL_FORMAT_FRACTAL_NZ=29,
                        torch_npu=SimpleNamespace(npu_format_cast=cast, npu_weight_quant_preprocess=native_preprocess),
                    )
                    scheme = scope[SCHEMES[0][1] + kind]()
                    layer = torch.nn.Module()
                    shapes = {"weight": (6, 64), "weight_scale": (6, 2)}
                    if kind == "FusedMoEMethod":
                        shapes = {
                            "w13_weight": (2, 6, 64),
                            "w2_weight": (2, 8, 32),
                            "w13_weight_scale": (2, 6, 2),
                            "w2_weight_scale": (2, 8, 1),
                        }
                    for name, shape in shapes.items():
                        dtype = torch.float32 if name.endswith("scale") else torch.uint8
                        value = torch.arange(torch.tensor(shape).prod().item()).reshape(shape).to(dtype)
                        setattr(layer, name, torch.nn.Parameter(value, requires_grad=False))
                    for cycle in range(3):
                        original = {name: getattr(layer, name).clone() for name in shapes}
                        scheme.process_weights_after_loading(layer)
                        calls = (cast.call_count, native_preprocess.call_count)
                        scheme.process_weights_after_loading(layer)
                        self.assertEqual((cast.call_count, native_preprocess.call_count), calls)
                        if kind == "LinearMethod":
                            self.assertEqual(layer.weight.shape, (6, 64))
                            self.assertEqual(layer.weight_scale.shape, (6, 2, 1))
                            self.assertEqual(scheme.x2_trans, transposed_preprocess)
                            self.assertEqual(native_preprocess.call_count, cycle + 1)
                            self.assertEqual(native_preprocess.call_args.kwargs["k_group_size"], -1)
                        else:
                            self.assertEqual(layer.w13_weight.shape, (2, 64, 6))
                            self.assertEqual(layer.w13_weight_scale.shape, (2, 2, 6, 1))
                            self.assertEqual(native_preprocess.call_count, 0)
                        scheme.restore_weights_for_rl_loading(layer)
                        self.assertEqual(cast.call_args.args[1], 2)
                        for name, value in original.items():
                            self.assertTrue(torch.equal(getattr(layer, name), value))
                            getattr(layer, name).data = value + 1
                        scheme.restore_weights_for_rl_loading(layer)

    def test_w4a8_restore_rejects_wrong_shape(self):
        scope = load_layout_methods(SCHEMES[0][0])
        scheme = scope[SCHEMES[0][1] + "LinearMethod"]()
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(torch.zeros(6, 64, dtype=torch.uint8), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(torch.ones(6, 2), requires_grad=False)
        scheme.process_weights_after_loading(layer)
        layer.weight.data = layer.weight.data.transpose(0, 1)
        with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
            scheme.restore_weights_for_rl_loading(layer)
        self.assertTrue(getattr(layer, HIFP4_TRANSFORMED_ATTR))

    def test_restore_failure_preserves_all_parameters(self):
        for relative, prefix in SCHEMES:
            for kind in ("LinearMethod", "FusedMoEMethod"):
                scope = load_layout_methods(relative)
                scheme = scope[prefix + kind]()
                layer = torch.nn.Module()
                shapes = {"weight": (6, 64), "weight_scale": (6, 2)}
                if kind == "FusedMoEMethod":
                    shapes = {
                        "w13_weight": (2, 6, 64),
                        "w2_weight": (2, 8, 32),
                        "w13_weight_scale": (2, 6, 2),
                        "w2_weight_scale": (2, 8, 1),
                    }
                for name, shape in shapes.items():
                    dtype = torch.float32 if name.endswith("scale") else torch.uint8
                    setattr(layer, name, torch.nn.Parameter(torch.ones(shape, dtype=dtype), requires_grad=False))
                scheme.process_weights_after_loading(layer)
                original_shapes = getattr(layer, HIFP4_ORIGINAL_SHAPES_ATTR)
                last_name = next(reversed(original_shapes))
                original_shapes[last_name] = (999,)
                before = {
                    name: (id(value), value.data_ptr(), value.clone(), value.stride())
                    for name, value in layer.named_parameters()
                }
                old_trans = getattr(scheme, "x2_trans", None)
                with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
                    scheme.restore_weights_for_rl_loading(layer)
                for name, (identity, pointer, value, stride) in before.items():
                    actual = getattr(layer, name)
                    self.assertEqual(id(actual), identity)
                    self.assertEqual(actual.data_ptr(), pointer)
                    self.assertEqual(actual.stride(), stride)
                    self.assertTrue(torch.equal(actual, value))
                self.assertEqual(getattr(scheme, "x2_trans", None), old_trans)
                self.assertTrue(getattr(layer, HIFP4_TRANSFORMED_ATTR))

    def test_second_npu_conversion_failure_preserves_parameters(self):
        scope = load_layout_methods(SCHEMES[0][0])
        scope.update(
            ACL_FORMAT_FRACTAL_NZ=29,
            torch_npu=SimpleNamespace(npu_format_cast=lambda tensor, fmt: tensor.clone()),
        )
        scheme = scope[SCHEMES[0][1] + "FusedMoEMethod"]()
        layer = torch.nn.Module()
        for name, shape in {
            "w13_weight": (2, 6, 64),
            "w2_weight": (2, 8, 32),
            "w13_weight_scale": (2, 6, 2),
            "w2_weight_scale": (2, 8, 1),
        }.items():
            dtype = torch.float32 if name.endswith("scale") else torch.uint8
            setattr(layer, name, torch.nn.Parameter(torch.ones(shape, dtype=dtype), requires_grad=False))
        checkpoint = {name: value.data_ptr() for name, value in layer.named_parameters()}
        scope["torch_npu"].npu_format_cast = Mock(side_effect=[layer.w13_weight.clone(), RuntimeError("NZ failed")])
        with self.assertRaisesRegex(RuntimeError, "NZ failed"):
            scheme.process_weights_after_loading(layer)
        self.assertFalse(getattr(layer, HIFP4_TRANSFORMED_ATTR, False))
        self.assertEqual(checkpoint, {name: value.data_ptr() for name, value in layer.named_parameters()})
        scope["torch_npu"].npu_format_cast = lambda tensor, fmt: tensor.clone()
        scheme.process_weights_after_loading(layer)
        before = {name: (value.data_ptr(), value.clone()) for name, value in layer.named_parameters()}
        scope["torch_npu"].npu_format_cast = Mock(
            side_effect=[layer.w13_weight.transpose(1, 2), RuntimeError("cast failed")]
        )
        with self.assertRaisesRegex(RuntimeError, "cast failed"):
            scheme.restore_weights_for_rl_loading(layer)
        for name, (pointer, value) in before.items():
            self.assertEqual(getattr(layer, name).data_ptr(), pointer)
            self.assertTrue(torch.equal(getattr(layer, name), value))
        self.assertTrue(getattr(layer, HIFP4_TRANSFORMED_ATTR))

    def test_nibble_repacking_matches_logical_transpose(self):
        for relative, _ in SCHEMES[1:]:
            scope = load_layout_methods(relative)
            codes = torch.arange(2 * 6 * 8, dtype=torch.uint8).reshape(2, 6, 8) % 16
            checkpoint = codes[..., 0::2] | (codes[..., 1::2] << 4)
            transposed = codes.transpose(1, 2)
            expected = transposed[..., 0::2] | (transposed[..., 1::2] << 4)
            actual = scope["_repack_hif4_moe_weight"](checkpoint)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(scope["_restore_hif4_moe_weight"](actual), checkpoint))


class TestHiFP4MC2(unittest.TestCase):
    def test_quant_params_and_allgather_use_local_quantization(self):

        type_path = ROOT / "vllm_ascend/quantization/quant_type.py"
        type_scope = {"Enum": Enum}
        type_tree = ast.parse(type_path.read_text(encoding="utf-8"))
        type_nodes = [node for node in type_tree.body if isinstance(node, ast.ClassDef)]
        exec(compile(ast.Module(body=type_nodes, type_ignores=[]), str(type_path), "exec"), type_scope)
        quant_type = type_scope.get("QuantType")
        self.assertIsNotNone(quant_type)
        path = ROOT / "vllm_ascend/ops/fused_moe/dataclass/moe_quant.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        nodes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
        scope = {"dataclass": dataclass, "torch": torch, "QuantType": quant_type, "__name__": __name__}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
        dispatcher_path = ROOT / "vllm_ascend/ops/fused_moe/token_dispatcher.py"
        tree = ast.parse(dispatcher_path.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TokenDispatcherWithAllGather")
        methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "token_dispatch"]
        node = ast.ClassDef(name=cls.name, bases=[], keywords=[], body=methods, decorator_list=[])
        native = Mock(return_value=(torch.zeros(3, 128), torch.arange(3), torch.tensor([3]), torch.ones(3)))
        scope.update(
            DeviceOperator=SimpleNamespace(npu_moe_init_routing=native),
            has_lora=lambda _: False,
            MoETokenDispatchOutput=lambda **kw: SimpleNamespace(**kw),
            MoEAllGatherCombineMetadata=lambda **kw: SimpleNamespace(**kw),
        )
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                str(dispatcher_path),
                "exec",
                flags=__future__.annotations.compiler_flag,
            ),
            scope,
        )
        quant_params_class = scope.get("MoEQuantParams")
        dispatcher_class = scope.get(cls.name)
        self.assertIsNotNone(quant_params_class)
        self.assertIsNotNone(dispatcher_class)
        for kind in (quant_type.W4A4HIF4, quant_type.W4A8HIF4MXFP8):
            quant = quant_params_class(quant_type=kind)
            self.assertFalse(quant.dispatch_with_quant)
            self.assertIsNone(quant.get_dst_type)
            self.assertIsNone(quant.get_scale_type)
            dispatcher = dispatcher_class()
            dispatcher.lora_context = None
            dispatcher.num_experts_local = 1
            dispatcher.top_k = 1
            inp = SimpleNamespace(
                quant=quant,
                hidden_states=torch.zeros(3, 128),
                topk_weights=torch.ones(3, 1),
                topk_ids=torch.zeros(3, 1, dtype=torch.int64),
                routing=SimpleNamespace(
                    pertoken_scale=torch.ones(3),
                    expert_map=None,
                    global_redundant_expert_num=0,
                    apply_router_weight_on_input=False,
                ),
            )
            result = dispatcher.token_dispatch(inp)
            self.assertEqual(native.call_args.kwargs["quant_mode"], -1)
            self.assertIsNone(native.call_args.kwargs["act_quant_type"])
            self.assertIsNone(native.call_args.kwargs["scale"])
            self.assertIsNone(result.dynamic_scale)

    def test_dispatch_and_combine_use_local_quantization(self):

        path = ROOT / "vllm_ascend/ops/fused_moe/token_dispatcher.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TokenDispatcherWithMC2")
        methods = []
        for method in cls.body:
            if not isinstance(method, ast.FunctionDef):
                continue
            if method.name in ("get_dispatch_mc2_kwargs", "token_dispatch", "get_combine_mc_kwargs"):
                methods.append(method)
        node = ast.ClassDef(name=cls.name, bases=[], keywords=[], body=methods, decorator_list=[])
        quant_types = SimpleNamespace(W4A4HIF4="w4a4", W4A8HIF4MXFP8="w4a8", W8A8MXFP="w8a8")
        scope = {
            "torch": torch,
            "QuantType": quant_types,
            "DynamicMXQuantScaleAlg": SimpleNamespace(CEIL=1),
            "_get_expert_token_nums_type": lambda _: 1,
            "MoETokenDispatchOutput": lambda **kwargs: SimpleNamespace(**kwargs),
            "MoEMC2CombineMetadata": lambda **kwargs: SimpleNamespace(**kwargs),
            "get_ascend_config": lambda: SimpleNamespace(combine_quant_mode=4),
        }
        module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
        exec(compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag), scope)
        dispatcher_class = scope.get(cls.name)
        self.assertIsNotNone(dispatcher_class)
        for quant_type in (quant_types.W4A4HIF4, quant_types.W4A8HIF4MXFP8, quant_types.W8A8MXFP):
            for shared in (False, True):
                for comm_mode in (None, 4):
                    with self.subTest(quant_type=quant_type, shared=shared, comm_mode=comm_mode):
                        dispatcher = dispatcher_class()
                        dispatcher.__dict__.update(
                            global_bs=1,
                            dynamic_mx_quant_scale_alg=0,
                            need_shared_expert_args=shared,
                            a6_need_extra_args=True,
                            need_extra_args=True,
                            need_expert_scale=False,
                            moe_all_to_all_group_name="test",
                            ep_world_size=2,
                            ep_rank_id=0,
                            mc2_comm_alg="test",
                        )
                        quant = SimpleNamespace(
                            quant_type=quant_type,
                            comm_quant_mode=comm_mode,
                            uses_local_activation_quant=quant_type != quant_types.W8A8MXFP,
                            dispatch_with_quant=quant_type == quant_types.W8A8MXFP,
                            is_mxfp=True,
                            is_fp8=False,
                            mxfp=SimpleNamespace(act_quant_type=torch.float8_e4m3fn),
                        )
                        inp = SimpleNamespace(
                            hidden_states=torch.zeros(3, 128),
                            topk_weights=torch.ones(3, 1),
                            topk_ids=torch.zeros(3, 1, dtype=torch.int64),
                            quant=quant,
                            routing=SimpleNamespace(expert_map=torch.arange(2), global_redundant_expert_num=0),
                        )
                        counts = torch.tensor([2, 1], dtype=torch.int32)
                        native = Mock(
                            return_value=(
                                inp.hidden_states,
                                torch.ones(3, 2),
                                "assist",
                                torch.tensor([2, 1]),
                                counts,
                                counts,
                                None,
                            )
                        )
                        scope["torch_npu"] = SimpleNamespace(npu_moe_distribute_dispatch_v2=native)
                        kwargs = dispatcher.get_dispatch_mc2_kwargs(inp)
                        result = dispatcher.token_dispatch(inp)
                        combine = dispatcher.get_combine_mc_kwargs(inp.hidden_states, result.combine_metadata)
                        if quant_type in (quant_types.W4A4HIF4, quant_types.W4A8HIF4MXFP8):
                            self.assertEqual(combine["comm_quant_mode"], 0)
                            self.assertEqual(kwargs["quant_mode"], 0)
                            self.assertNotIn("y_dtype", kwargs)
                            self.assertIsNone(result.dynamic_scale)
                            self.assertIs(combine["tp_send_counts"], counts)
                        else:
                            self.assertEqual(kwargs["quant_mode"], 4 if shared or comm_mode else 2)
                            self.assertEqual("y_dtype" in kwargs, shared)
                            self.assertIsNotNone(result.dynamic_scale)
                            self.assertEqual(combine["tp_send_counts"].numel(), 1)


if __name__ == "__main__":
    unittest.main()
