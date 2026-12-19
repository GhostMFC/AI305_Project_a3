"""在新机器上重建部署副本：复制小文件、链接大权重、改写绝对路径。

老师指南要求迁移机器后重新准备部署副本，原始权重保持不动。
副本只改路径，不改网络结构、动作维度、归一化统计量或权重内容。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

from .contract import file_record, now_text

COPY_FILES = ('config.json', 'policy_preprocessor.json', 'policy_postprocessor.json',
              'policy_preprocessor_step_5_normalizer_processor.safetensors',
              'policy_postprocessor_step_0_unnormalizer_processor.safetensors',
              'a3_inference_manifest.json', 'a3_dependencies.json',
              'train_config.json')  # 推理不需要，复现训练配置时需要

# 公开 LeRobot 0.5.1 不认识的已核对扩展字段；只对 expert_variant=base 的发布配置移除。
UNREVIEWED_KEYS = (
    'pretrained_revision', 'expert_variant', 'residual_width_multiplier',
    'residual_kernel_size', 'residual_scale', 'boundary_width_multiplier',
    'boundary_scale', 'boundary_loss_weight', 'transition_loss_boost',
    'transition_window',
)


def build_deploy_copy(source, dest, dependency):
    source = Path(source).resolve()
    dest = Path(dest).resolve()
    dependency = Path(dependency).resolve()
    if not (source / 'model.safetensors').is_file():
        raise FileNotFoundError(f'原始权重不完整: {source / "model.safetensors"}')
    if not (dependency / 'config.json').is_file():
        raise FileNotFoundError(f'VLM 依赖配置不存在: {dependency}')
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f'部署副本目录已存在且非空: {dest}')
    dest.mkdir(parents=True, exist_ok=True)

    for name in COPY_FILES:
        if (source / name).is_file():
            shutil.copy2(source / name, dest / name)
    shutil.copytree(source / 'tokenizer', dest / 'tokenizer')
    os.symlink(os.path.relpath(source / 'model.safetensors', dest),
               dest / 'model.safetensors')

    config = json.loads((dest / 'config.json').read_text(encoding='utf-8'))
    if config.get('expert_variant') == 'base':
        for key in UNREVIEWED_KEYS:
            config.pop(key, None)
    config['vlm_model_name'] = str(dependency)
    (dest / 'config.json').write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    pre = json.loads((dest / 'policy_preprocessor.json').read_text(encoding='utf-8'))
    for step in pre['steps']:
        if step['registry_name'] == 'tokenizer_processor':
            step['config']['tokenizer_name'] = str(dest / 'tokenizer')
    (dest / 'policy_preprocessor.json').write_text(
        json.dumps(pre, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    (dest / 'a3_dependencies.json').write_text(
        json.dumps({'repo_id': str(dependency), 'root': str(dependency)},
                   indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    files = [file_record(path, dest) for path in sorted(dest.rglob('*')) if path.is_file()]
    manifest = {'created_at': now_text(), 'source': str(source), 'dest': str(dest),
                'dependency': str(dependency), 'weights_symlink': 'model.safetensors',
                'files': files}
    (dest / 'deployment_manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return manifest


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description='重建部署副本并改写路径')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--dest', type=Path, required=True)
    parser.add_argument('--dependency', type=Path, required=True,
                        help='SmolVLM2 配置目录（models/dependencies/smolvlm_config）')
    args = parser.parse_args(argv)
    manifest = build_deploy_copy(args.source, args.dest, args.dependency)
    print(json.dumps({key: manifest[key] for key in
                      ('created_at', 'source', 'dest', 'dependency')},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
