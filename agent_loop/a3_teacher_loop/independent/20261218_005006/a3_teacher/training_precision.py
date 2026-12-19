"""课程的 FP32 权重加载与显式 Accelerate 精度设置。"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from importlib import import_module
import json
from pathlib import Path
import sys
from unittest.mock import patch

MARKER = 'a3_training_precision.json'
_PROJECTIONS = ('state_proj', 'action_in_proj', 'action_out_proj',
                'action_time_mlp_in', 'action_time_mlp_out')
_BENCHMARK = 'a3_dual_arm_sim.workflows.benchmark_cookie_batch_cli'


def _target_modules(policy):
    model = policy.model
    return (model.vlm_with_expert.lm_expert, *(getattr(model, name) for name in _PROJECTIONS))


def _dtype_counts(params):
    return dict(Counter(str(p.dtype) for p in params))


def weight_precision(policy):
    import torch

    target = [p for module in _target_modules(policy) for p in module.parameters()]
    trainable = [p for p in policy.parameters() if p.requires_grad]
    target_ids = {id(p) for p in target}
    if not target or any(p.dtype != torch.float32 for p in target):
        raise RuntimeError('动作专家与投影参数必须为 FP32')
    return {'fp32_expert': True, 'expert_projection_dtypes': _dtype_counts(target),
            'trainable_dtypes': _dtype_counts(trainable),
            'frozen_backbone_dtypes': _dtype_counts(
                p for p in policy.parameters() if not p.requires_grad and id(p) not in target_ids)}


def optimizer_precision(optimizer):
    """核对真实 AdamW 矩，不把 step 标量或尚未使用的参数当矩。"""
    import torch

    first, second = Counter(), Counter()
    for parameter, state in optimizer.state.items():
        if not state:
            continue
        m, v = state.get('exp_avg'), state.get('exp_avg_sq')
        if (not isinstance(m, torch.Tensor) or not isinstance(v, torch.Tensor)
                or m.shape != parameter.shape or v.shape != parameter.shape
                or not parameter.requires_grad or parameter.dtype != torch.float32
                or m.dtype != torch.float32 or v.dtype != torch.float32):
            raise RuntimeError('AdamW 矩和参与优化的主参数必须均为 FP32')
        first[str(m.dtype)] += 1
        second[str(v.dtype)] += 1
    if not first:
        raise RuntimeError('检查点尚无可核验的 AdamW 状态')
    return {'exp_avg': dict(first), 'exp_avg_sq': dict(second)}


def precision_marker(checkpoint):
    marker = Path(checkpoint) / MARKER
    if not marker.exists():
        return None
    record = json.loads(marker.read_text(encoding='utf-8'))
    if (not isinstance(record, dict) or record.get('schema_version') != 1
            or record.get('fp32_expert') is not True):
        raise ValueError(f'无效的课程精度标记: {marker}')
    return record


def write_precision_marker(checkpoint, evidence):
    path = Path(checkpoint) / MARKER
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps({'schema_version': 1, **evidence}, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def load_fp32_policy(policy_cls, checkpoint, *, config, device=None, require_fp32=False, **kwargs):
    """先设置目标张量的 dtype，再用 safetensors 严格复制权重。"""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_model

    weights = Path(checkpoint) / 'model.safetensors'
    # 权重已在本地 checkpoint；只构建结构，避免先加载一份主干。
    old_load = config.load_vlm_weights
    config.load_vlm_weights = False
    try:
        policy = policy_cls(config, **kwargs)
    finally:
        config.load_vlm_weights = old_load
    target_modules = _target_modules(policy)
    for module in target_modules:
        module.float()
    state = policy.state_dict(keep_vars=True)
    target_ids = {id(tensor) for module in target_modules
                  for tensor in module.state_dict(keep_vars=True).values()}
    target_keys = {name for name, tensor in state.items() if id(tensor) in target_ids and tensor.is_floating_point()}
    with safe_open(str(weights), framework='pt', device='cpu') as source:
        keys = set(source.keys())
        aliases = source.metadata() or {}
        for name, tensor in state.items():
            source_name = name if name in keys else aliases.get(name)
            if source_name is None or source_name not in keys or not tensor.is_floating_point():
                continue  # 缺键、异常键和尺寸仍由严格加载检查。
            dtype_name = source.get_slice(source_name).get_dtype()
            if name in target_keys:
                if require_fp32 and dtype_name != 'F32':
                    raise ValueError(f'续训或评测检查点的 {name} 必须在磁盘上为 FP32，实际为 {dtype_name}')
                if dtype_name not in ('F32', 'BF16', 'F16', 'F64'):
                    raise ValueError(f'动作专家权重 {name} 的 dtype 不受支持: {dtype_name}')
            else:
                dtype = {'F32': torch.float32, 'BF16': torch.bfloat16,
                         'F16': torch.float16, 'F64': torch.float64}.get(dtype_name)
                if dtype is None:
                    raise ValueError(f'主干权重 {name} 的 dtype 不受支持: {dtype_name}')
                tensor.data = tensor.data.to(dtype=dtype)
    load_model(policy, str(weights), strict=True, device='cpu')
    weight_precision(policy)
    return policy.to(config.device if device is None else device).eval()


@contextmanager
def scoped_fp32_loader(policy_cls, checkpoint, *, mode, on_load, require_fp32=False):
    """借用 LeRobot 的工厂配置流程，只替换本次本地检查点的加载。"""
    checkpoint = Path(checkpoint).resolve()
    original = policy_cls.from_pretrained

    def load(cls, pretrained_name_or_path, *, config=None, strict=False, **kwargs):
        if Path(pretrained_name_or_path).resolve() != checkpoint:
            return original(pretrained_name_or_path, config=config, strict=strict, **kwargs)
        config.use_amp = False  # BF16 由 Accelerator 控制，课程评测保持 FP32 权重计算路径。
        policy = load_fp32_policy(cls, checkpoint, config=config,
                                  require_fp32=require_fp32, **kwargs)
        evidence = weight_precision(policy)
        if mode == 'train' and (not evidence['trainable_dtypes']
                                or set(evidence['trainable_dtypes']) != {'torch.float32'}
                                or any(p.requires_grad for p in policy.model.vlm_with_expert.vlm.parameters())):
            raise RuntimeError('FP32 方案要求主干冻结、可训练参数使用 FP32')
        on_load(evidence)
        return policy

    with patch.object(policy_cls, 'from_pretrained', classmethod(load)):
        yield


def explicit_accelerator(accelerator_factory, mode, *, cpu=False, **kwargs):
    """同时核对 Accelerator 状态和实际进入的 autocast 上下文。"""
    import torch

    accelerator = accelerator_factory(mixed_precision=mode, cpu=cpu, **kwargs)
    device = accelerator.device.type
    if accelerator.mixed_precision != mode or accelerator.num_processes != 1:
        raise RuntimeError(f'Accelerate 未按单进程 {mode} 模式启动')
    if mode == 'bf16' and device == 'cuda' and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('选定 CUDA 设备没有原生 BF16 支持')
    with accelerator.autocast():
        enabled = torch.is_autocast_enabled(device)
        dtype = torch.get_autocast_dtype(device) if enabled else None
    if enabled != (mode == 'bf16') or (mode == 'bf16' and dtype != torch.bfloat16):
        raise RuntimeError(f'Accelerate 实际 autocast 与请求不一致: {enabled=}, {dtype=}')
    return accelerator, {'requested': mode, 'actual': accelerator.mixed_precision,
                         'device': device, 'autocast_enabled': enabled,
                         'autocast_dtype': str(dtype) if dtype is not None else None}


@contextmanager
def install_requested_sdpa():
    from a3_dual_arm_sim.learning.smolvla_attention import install_sdpa_attention
    from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel

    original = SmolVLMWithExpertModel.get_attention_interface
    try:
        if (install_sdpa_attention() is not True
                or SmolVLMWithExpertModel.get_attention_interface is original):
            raise RuntimeError('合同要求 SDPA，但 SmolVLA SDPA 安装失败')
        yield
    finally:
        SmolVLMWithExpertModel.get_attention_interface = original


def main(argv=None):
    parser = argparse.ArgumentParser(description='按课程 FP32 权重协议加载模型')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('benchmark_args', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if precision_marker(args.checkpoint) is None:
        parser.error('FP32 评测缺少权重精度标记')
    benchmark_args = args.benchmark_args
    if benchmark_args[:1] == ['--']:
        benchmark_args = benchmark_args[1:]
    if ('--workers' not in benchmark_args
            or benchmark_args[benchmark_args.index('--workers') + 1:][:1] != ['1']):
        parser.error('FP32 评测要求单进程 --workers 1')
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    loaded = []
    def report(evidence):
        loaded.append(evidence)
        print(json.dumps({'evaluation_precision': {**evidence, 'autocast': 'no'}}), flush=True)

    with scoped_fp32_loader(SmolVLAPolicy, args.checkpoint, mode='eval', on_load=report,
                           require_fp32=True), patch.object(sys, 'argv', [_BENCHMARK, *benchmark_args]):
        result = import_module(_BENCHMARK).main()
    if not loaded:
        raise RuntimeError('评测未加载合同要求的 FP32 检查点')
    return result


if __name__ == '__main__':
    raise SystemExit(main())
