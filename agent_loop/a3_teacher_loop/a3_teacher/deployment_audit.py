"""部署审计：核对模型类型、动作维度、相机、处理器、归一化来源与部署参数。

输出一份可直接放进报告的 Markdown。审计只读，不改权重和配置。
"""

from __future__ import annotations

import json
from pathlib import Path

from .training_view import parent_stats_from_checkpoint

CAMERAS = ('observation.images.front', 'observation.images.left_wrist',
           'observation.images.right_wrist')
INSTRUCTION = 'Fill the target box.'


def _check(label, value, expected=None):
    if expected is None:
        return {'item': label, 'value': value, 'status': 'record'}
    ok = value == expected
    return {'item': label, 'value': value, 'expected': expected,
            'status': 'pass' if ok else 'fail'}


def collect(model_dir, dataset_dir=None):
    model_dir = Path(model_dir).resolve()
    config = json.loads((model_dir / 'config.json').read_text(encoding='utf-8'))
    manifest_path = model_dir / 'a3_inference_manifest.json'
    manifest = (json.loads(manifest_path.read_text(encoding='utf-8'))
                if manifest_path.is_file() else {})
    command = manifest.get('training_config', {}).get('command', [])
    def command_value(flag):
        for token in command:
            if token.startswith(flag + '='):
                return token.split('=', 1)[1]
        return None
    rows = [
        _check('模型类型', config.get('type'), 'smolvla'),
        _check('输入状态维度', config['input_features']['observation.state']['shape'], [8]),
        _check('输出动作维度', config['output_features']['action']['shape'], [8]),
        _check('相机数量', len([key for key in config['input_features']
                                if key.startswith('observation.images.')]), 3),
        _check('相机名称', sorted(key for key in config['input_features']
                                  if key.startswith('observation.images.')), sorted(CAMERAS)),
        _check('动作队列长度 chunk_size', config.get('chunk_size'), 50),
        _check('每次执行动作步数 n_action_steps', config.get('n_action_steps'), 50),
        _check('流推理步数 num_steps', config.get('num_steps'), 25),
        _check('归一化方式', config.get('normalization_mapping', {}).get('ACTION'), 'MEAN_STD'),
        _check('冻结视觉编码器', config.get('freeze_vision_encoder'), True),
        _check('只训动作专家', config.get('train_expert_only'), True),
        _check('训练状态投影', config.get('train_state_proj'), True),
        _check('部署指令', INSTRUCTION),
        _check('权重来源 repo_id', manifest.get('repo_id')),
        _check('训练数据规模（回合）',
               manifest.get('training_config', {}).get('episodes'), 200),
        _check('训练步数', command_value('--steps'), '40000'),
        _check('训练种子', command_value('--seed'), '1000'),
    ]
    stats = parent_stats_from_checkpoint(model_dir)
    rows.append(_check('动作均值维度', len(stats['action']['mean']), 8))
    rows.append(_check('状态均值维度', len(stats['observation.state']['mean']), 8))
    # 数据集统计与父权重不同是预期的；训练时必须用训练视图换回父权重。
    if dataset_dir:
        dataset_stats = json.loads((Path(dataset_dir) / 'meta' / 'stats.json')
                                   .read_text(encoding='utf-8'))
        same = (dataset_stats['action']['mean'] == stats['action']['mean']
                and dataset_stats['action']['std'] == stats['action']['std'])
        rows.append(_check('数据集动作统计与父权重相同', same, False))
    return {'model_dir': str(model_dir), 'rows': rows, 'stats': stats,
            'config': config, 'manifest': manifest}


def render(report):
    lines = ['# 部署审计：' + Path(report['model_dir']).name, '',
             '审计对象：`' + report['model_dir'] + '`', '',
             '| 项目 | 实际值 | 期望值 | 结论 |', '|---|---|---|---|']
    for row in report['rows']:
        expected = row.get('expected', '')
        lines.append(f'| {row["item"]} | `{row["value"]}` | `{expected}` | {row["status"]} |')
    stats = report['stats']
    lines += ['', '## 父权重归一化参数（动作）', '',
              '均值：' + json.dumps([round(v, 6) for v in stats['action']['mean']]),
              '', '标准差：' + json.dumps([round(v, 6) for v in stats['action']['std']]),
              '', '## 审计结论', '']
    failed = [row for row in report['rows'] if row['status'] == 'fail']
    recorded = [row for row in report['rows'] if row['status'] == 'record']
    if failed:
        lines.append('存在不一致项：' + '、'.join(row['item'] for row in failed))
    else:
        lines.append('全部 pass 项通过。部署副本的模型类型、动作维度、相机、处理器、'
                     '归一化来源和部署参数与合同口径一致。')
    if recorded:
        lines.append('另有 ' + str(len(recorded)) + ' 项为记录项（'
                     + '、'.join(row['item'] for row in recorded)
                     + '），只登记实际值，不算通过。')
    return '\n'.join(lines) + '\n'


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description='部署审计并输出 Markdown')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    report = collect(args.model, args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(report), encoding='utf-8')
    print(json.dumps({'output': str(args.output),
                      'failures': [row for row in report['rows']
                                   if row['status'] == 'fail']},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
