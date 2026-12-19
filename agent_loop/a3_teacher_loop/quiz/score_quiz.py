"""给第 2 批 Sol 诊断质量测验打分。

每个片段由 Sol 交一份 JSON（文件名 <片段编号>.json），本脚本只做对照统计：
结论是否一致、正常片段误报率、证据不足是否停在遮挡片段、分叉步偏差。
它不参与考试判定，也不改写任何档案。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_result(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        return {'_error': str(error)}


def score(quiz_path, results_dir):
    quiz = json.loads(Path(quiz_path).read_text(encoding='utf-8'))
    results_dir = Path(results_dir)
    tolerance = int(quiz.get('tolerance_steps', 30))
    rows = []
    normal = anomalies = insufficient = 0
    correct = 0
    false_positive = 0
    branch_errors = []
    submitted = 0

    for clip in quiz['clips']:
        path = results_dir / f"{clip['id']}.json"
        result = load_result(path) if path.is_file() else {'_missing': True}
        expected = clip['expected_assessment']
        actual = result.get('assessment')
        match = actual == expected
        correct += int(match)
        if expected == 'no_anomaly_observed':
            normal += 1
            false_positive += int(actual == 'suspected_anomaly')
        elif expected == 'suspected_anomaly':
            anomalies += 1
        else:
            insufficient += 1
        if path.is_file() and '_error' not in result and '_missing' not in result:
            submitted += 1

        branch_error = None
        expected_branch = clip.get('expected_branch_step')
        actual_branch = result.get('branch_step')
        if expected_branch is not None and isinstance(actual_branch, int):
            branch_error = abs(actual_branch - expected_branch)
            branch_errors.append(branch_error)

        rows.append({
            'id': clip['id'],
            'expected': expected,
            'actual': actual,
            'match': match,
            'submitted': path.is_file() and '_missing' not in result,
            'expected_first_visible_step': clip.get('expected_first_visible_step'),
            'actual_first_visible_step': result.get('first_visible_step'),
            'expected_branch_step': expected_branch,
            'actual_branch_step': actual_branch,
            'branch_error': branch_error,
            'explanation': result.get('explanation'),
        })

    total = len(quiz['clips'])
    return {
        'quiz_id': quiz.get('quiz_id'),
        'total': total,
        'submitted': submitted,
        'assessment_accuracy': round(correct / total, 4) if total else None,
        'normal_false_positive_rate': round(false_positive / normal, 4) if normal else None,
        'insufficient_evidence_clips': insufficient,
        'suspected_anomaly_clips': anomalies,
        'branch_step_mae': (round(sum(branch_errors) / len(branch_errors), 2)
                            if branch_errors else None),
        'branch_within_tolerance': (sum(1 for value in branch_errors if value <= tolerance)
                                    if branch_errors else None),
        'rows': rows,
    }


def main():
    parser = argparse.ArgumentParser(description='Sol 诊断质量测验打分')
    parser.add_argument('--quiz', required=True, help='quiz_<日期>.json')
    parser.add_argument('--results', required=True, help='Sol 提交的 JSON 目录')
    parser.add_argument('--output', help='评分结果 JSON；省略时打印到终端')
    args = parser.parse_args()
    report = score(args.quiz, args.results)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text, encoding='utf-8')
    else:
        print(text)


if __name__ == '__main__':
    main()
