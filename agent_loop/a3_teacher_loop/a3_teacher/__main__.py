"""本地 CLI 入口。"""
import argparse
import json
from pathlib import Path
import sys

# 已经自带参数解析的模块直接转发剩余参数，避免两套参数定义走样。
DELEGATED = {
    'exam': 'a3_teacher.exam',
    'train-view': 'a3_teacher.training_view',
    'judge': 'a3_teacher.judge',
    'deployment-audit': 'a3_teacher.deployment_audit',
    'deploy-copy': 'a3_teacher.deploy_copy',
    'loop': 'a3_teacher.loop',
    'recovery': 'a3_teacher.recovery',
    'job': 'a3_teacher.training_job',
    'course-train': 'a3_teacher.course_train',
    'offline-development': 'a3_teacher.offline_development',
    'heldout-collection': 'a3_teacher.heldout_collection',
    'development-gate': 'a3_teacher.development_gate',
    'development-screen': 'a3_teacher.development_screen',
    'node': 'a3_teacher.course_node',
}


def _contract_command(args):
    from .contract import build_contract, create_contract, load_contract, verify_registry

    if args.contract_action == 'new':
        groups = json.loads(args.groups_json) if args.groups_json else None
        deployment = None
        if args.candidate_of or args.inference_seed_policy:
            deployment = {'n_action_steps': args.n_action_steps,
                          'num_steps': args.num_steps,
                          'inference_seed': args.inference_seed}
            if args.inference_seed_policy:
                deployment['inference_seed_policy'] = args.inference_seed_policy
        contract = build_contract(
            purpose=args.purpose, parent_dir=args.parent,
            groups=groups, candidate_of=args.candidate_of,
            examined_model=args.examined_model,
            task=args.eval_task, profile=args.profile, repeats=args.repeats,
            deployment=deployment)
        if args.course_config:
            # 课程扩展先校验再冻结，禁止覆盖历史合同身份或父权重。
            config = json.loads(Path(args.course_config).read_text(encoding='utf-8'))
            allowed = {'stage', 'node_id', 'data_manifest', 'training', 'budget',
                       'panels', 'parent_node_id', 'parent_experiment', 'callback', 'changed_factor'}
            if set(config) - allowed:
                raise ValueError(f'课程配置含未知字段: {sorted(set(config) - allowed)}')
            for key, value in config.items():
                if key in ('training', 'budget'):
                    contract[key].update(value)
                else:
                    contract[key] = value
            from .contract import validate_course_training
            validate_course_training(contract)
        path, contract = create_contract(args.output_root, contract)
        print(json.dumps({'path': str(path), 'contract_id': contract['contract_id'],
                          'seeds': contract['seeds']['groups'],
                          'examined_model': contract['examined_model']['path'],
                          'evaluation': contract.get('evaluation')},
                         indent=2, ensure_ascii=False))
    elif args.contract_action == 'check':
        contract = load_contract(args.path, verify_model=not args.skip_model)
        examined = contract.get('examined_model')
        print(json.dumps({'ok': True, 'contract_id': contract['contract_id'],
                          'parent_problems': verify_registry(contract['parent']),
                          'examined_problems': (verify_registry(examined)
                                                if examined is not None else [])},
                         indent=2, ensure_ascii=False))


def _ledger_command(args):
    from .ledger import read_ledger
    rows, status = read_ledger(args.root)
    print(json.dumps({'status': status, 'rows': rows}, indent=2, ensure_ascii=False))


def _archive_command(args):
    from .archive import Archive, discover

    if args.archive_action == 'list':
        rows = []
        for archive in discover(args.root):
            rows.append({'archive': str(archive.directory), 'seed': archive.seed,
                         'steps': archive.declared_steps,
                         'success': bool(archive.result.get('success'))})
        print(json.dumps({'root': args.root, 'archives': rows}, indent=2, ensure_ascii=False))
    elif args.archive_action == 'summary':
        print(json.dumps(Archive(args.path, cache_root=args.cache).summary(),
                         indent=2, ensure_ascii=False))
    elif args.archive_action == 'view':
        print(json.dumps(Archive(args.path, cache_root=args.cache).view(
            start=args.start, stop=args.stop, camera=args.camera,
            max_frames=args.max_frames, stride=args.stride), indent=2, ensure_ascii=False))
    elif args.archive_action == 'zoom':
        print(json.dumps(Archive(args.path, cache_root=args.cache).zoom(
            step=args.step, camera=args.camera, box=tuple(args.box),
            scale=args.scale), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(Archive(args.path).actions(start=args.start, limit=args.limit),
                         indent=2, ensure_ascii=False))


def _pool_command(args):
    from .failure_pool import build_from_root, load_pool

    if args.pool_action == 'build':
        print(json.dumps(build_from_root(args.root, args.output,
                                         per_label=args.per_label, cache_root=args.cache,
                                         min_steps=args.min_steps,
                                         unique_seeds=args.unique_seeds and not args.allow_duplicate_seeds),
                         indent=2, ensure_ascii=False))
    else:
        rows = load_pool(args.input)
        print(json.dumps({'episodes': len(rows), 'rows': rows}, indent=2, ensure_ascii=False))


def _longform_command(args):
    from .archive import Archive

    archive = Archive(args.path)
    if args.longform_action == 'replay-check':
        from .longform import replay_to
        course, metrics = replay_to(archive, args.step, check_every=args.check_every)
        course.close()
        print(json.dumps({'archive': str(archive.directory), 'ok': True,
                          'replay': metrics}, indent=2, ensure_ascii=False))
    elif args.longform_action == 'preflight':
        from .longform import archive_preflight
        print(json.dumps(archive_preflight(archive, args.step), indent=2, ensure_ascii=False))
    elif args.longform_action == 'takeover':
        from .longform import takeover
        result = takeover(archive, args.step, max_steps=args.max_steps,
                          output=args.output,
                          skip_support=not args.no_skip_support,
                          contact_guard=not args.no_contact_guard,
                          allow_infeasible=args.allow_infeasible,
                          vision_work=args.vision_work, side=args.side)
        if args.ledger_root:
            # 接管结果是一等实验证据，按唯一编号写进账本，重复运行会被拒绝。
            from .ledger import Ledger
            takeover_id = args.takeover_id or f'{archive.name}_step{args.step}'
            with Ledger(args.ledger_root) as ledger:
                ledger.add('takeover_completed', takeover_id=takeover_id,
                           archive=result['archive'], start_step=result['start_step'],
                           feasible=result['feasible'], success=result['success'],
                           final_judge=result.get('final_judge'),
                           cookies_in_target_start=result.get('cookies_in_target_start'),
                           cookies_in_target_end=result.get('cookies_in_target_end'),
                           expert_phase_end=result.get('expert_phase_end'),
                           expert_failure_reason=result.get('expert_failure_reason'))
            result['takeover_id'] = takeover_id
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.longform_action == 'candidates':
        from .longform import scan_candidates
        print(json.dumps(scan_candidates(archive, max_count=args.max_count),
                         indent=2, ensure_ascii=False))
    else:
        from .longform import check_diagnosis
        viewed = ([int(x) for x in args.viewed_steps.split(',') if x.strip()]
                  if args.viewed_steps else None)
        proposal = json.loads(Path(args.input).read_text(encoding='utf-8'))
        print(json.dumps(check_diagnosis(archive, proposal, viewed_steps=viewed),
                         indent=2, ensure_ascii=False))


def main():
    argv = sys.argv[1:]
    if argv and argv[0] in DELEGATED:
        import importlib
        module = importlib.import_module(DELEGATED[argv[0]])
        delegated_args = argv[1:]
        if argv[0] == 'loop' and delegated_args and delegated_args[0] == 'loop':
            delegated_args = delegated_args[1:]
        module.main(delegated_args)
        return

    cli = argparse.ArgumentParser()
    tasks = cli.add_subparsers(dest='task', required=True)
    smoke = tasks.add_parser('smoke')
    smoke.add_argument('stage', choices=('observe', 'control', 'replay'))
    tasks.add_parser('doctor')
    student = tasks.add_parser('import-student')
    student.add_argument('--diagnostic', required=True)
    student.add_argument('--output-root', required=True)
    student.add_argument('--seed', required=True, type=int)
    student.add_argument('--extra-steps', default=8, type=int)
    diagnosis = tasks.add_parser('validate-diagnosis')
    diagnosis.add_argument('--input', required=True)
    diagnosis.add_argument('--output-root', required=True)
    diagnosis.add_argument('--create-branch', action='store_true')
    lift = tasks.add_parser('lift-window', help='本地开发：第 90 步同起点抬升对照')
    lift.add_argument('--experiment', required=True)
    lift.add_argument('--archive-root')
    lift.add_argument('--archive-id')
    lift.add_argument('--init-only', action='store_true')
    lift.add_argument('--interrupt-after-control', action='store_true',
                      help='验收用：对照回执落盘后退出 73')

    contract = tasks.add_parser('contract', help='实验合同：新建与核对')
    actions = contract.add_subparsers(dest='contract_action', required=True)
    new = actions.add_parser('new')
    new.add_argument('--output-root', required=True)
    new.add_argument('--parent', required=True, help='父权重部署副本目录')
    new.add_argument('--purpose', required=True)
    new.add_argument('--course-config', help='课程节点配置 JSON，合并并校验后冻结')
    new.add_argument('--groups-json', help='覆盖默认种子分组，JSON 对象')
    new.add_argument('--candidate-of', help='候选合同：父合同编号')
    new.add_argument('--examined-model',
                     help='被考模型目录；默认为 --parent（初始权重）')
    # 这里不能用 --task：它会覆盖顶层子命令的 args.task，导致命令分派落到 doctor。
    new.add_argument('--eval-task', dest='eval_task', choices=('2x5', '2x10'),
                     default='2x5')
    new.add_argument('--profile', choices=('basic', 'medium', 'advanced'),
                     default='basic')
    new.add_argument('--repeats', type=int, default=2,
                     help='同一环境种子的有效重复次数（正式口径 2）')
    new.add_argument('--n-action-steps', type=int, default=50)
    new.add_argument('--num-steps', type=int, default=25)
    new.add_argument('--inference-seed', type=int, default=20261209,
                     help='固定推理种子时使用的数值')
    new.add_argument('--inference-seed-policy',
                     choices=('episode_seed', 'fixed'),
                     help='默认 episode_seed；要固定成 1000 时显式写 fixed')
    check = actions.add_parser('check')
    check.add_argument('path')
    check.add_argument('--skip-model', action='store_true')

    ledger = tasks.add_parser('ledger', help='只读查看账本状态')
    ledger.add_argument('root')

    archive = tasks.add_parser('archive', help='长回合诊断档案：摘要、动作、看帧、放大')
    archive_actions = archive.add_subparsers(dest='archive_action', required=True)
    archive_list = archive_actions.add_parser('list')
    archive_list.add_argument('--root', required=True)
    archive_summary = archive_actions.add_parser('summary')
    archive_summary.add_argument('--path', required=True)
    archive_summary.add_argument('--cache', help='PNG 缓存根目录')
    archive_view = archive_actions.add_parser('view')
    archive_view.add_argument('--path', required=True)
    archive_view.add_argument('--start', type=int, default=0)
    archive_view.add_argument('--stop', type=int)
    archive_view.add_argument('--camera', default='left_wrist',
                              choices=('front', 'left_wrist', 'right_wrist'))
    archive_view.add_argument('--max-frames', type=int, default=12)
    archive_view.add_argument('--stride', type=int)
    archive_view.add_argument('--cache', help='PNG 缓存根目录')
    archive_zoom = archive_actions.add_parser('zoom')
    archive_zoom.add_argument('--path', required=True)
    archive_zoom.add_argument('--step', type=int, required=True)
    archive_zoom.add_argument('--camera', default='left_wrist',
                              choices=('front', 'left_wrist', 'right_wrist'))
    archive_zoom.add_argument('--box', nargs=4, type=float,
                              default=(0.25, 0.25, 0.75, 0.75))
    archive_zoom.add_argument('--scale', type=int, default=3)
    archive_zoom.add_argument('--cache', help='PNG 缓存根目录')
    archive_step = archive_actions.add_parser('actions')
    archive_step.add_argument('--path', required=True)
    archive_step.add_argument('--start', type=int, default=0)
    archive_step.add_argument('--limit', type=int, default=10)

    pool = tasks.add_parser('pool', help='失败池：分类、构建、查看')
    pool_actions = pool.add_subparsers(dest='pool_action', required=True)
    pool_build = pool_actions.add_parser('build')
    pool_build.add_argument('--root', required=True)
    pool_build.add_argument('--output', required=True)
    pool_build.add_argument('--per-label', type=int)
    pool_build.add_argument('--min-steps', type=int, default=100,
                            help='少于此步数的短冒烟不进池')
    pool_build.add_argument('--allow-duplicate-seeds', action='store_true',
                            help='兼容旧命令；默认已按完整案件保留同种子档案')
    pool_build.add_argument('--unique-seeds', action='store_true',
                            help='仅用于旧式浏览，显式按种子去重')
    pool_build.add_argument('--cache', help='PNG 缓存根目录')
    pool_list = pool_actions.add_parser('list')
    pool_list.add_argument('--input', required=True)

    longform = tasks.add_parser('longform', help='长回放、专家接管与诊断校验')
    longform_actions = longform.add_subparsers(dest='longform_action', required=True)
    replay = longform_actions.add_parser('replay-check')
    replay.add_argument('--path', required=True)
    replay.add_argument('--step', type=int, required=True)
    replay.add_argument('--check-every', type=int, default=250)
    preflight = longform_actions.add_parser('preflight', help='只重放并检查接管门禁，不执行专家动作')
    preflight.add_argument('--path', required=True)
    preflight.add_argument('--step', type=int, required=True)
    take = longform_actions.add_parser('takeover')
    take.add_argument('--path', required=True)
    take.add_argument('--step', type=int, required=True)
    take.add_argument('--vision-work', required=True, help='本案可信宿主的视觉账本目录')
    take.add_argument('--side', choices=('near', 'far'), required=True)
    take.add_argument('--max-steps', type=int, default=1500)
    take.add_argument('--output')
    take.add_argument('--no-skip-support', action='store_true')
    take.add_argument('--no-contact-guard', action='store_true')
    take.add_argument('--allow-infeasible', action='store_true',
                      help='已禁用：不能绕过一致性门禁')
    take.add_argument('--ledger-root', help='把接管结果写进这个账本目录')
    take.add_argument('--takeover-id', help='账本唯一编号；默认档案名+步号')
    candidates = longform_actions.add_parser('candidates', help='扫描可接管的中间状态')
    candidates.add_argument('--path', required=True)
    candidates.add_argument('--max-count', type=int, default=9,
                            help='最大入盒数，默认 9')
    check = longform_actions.add_parser('diagnosis-check')
    check.add_argument('--path', required=True)
    check.add_argument('--input', required=True)
    check.add_argument('--viewed-steps', help='本会话看过的步号，逗号分隔')

    args = cli.parse_args()
    if args.task == 'smoke':
        from .smoke import run
        run(args.stage)
    elif args.task == 'import-student':
        from .student import import_from_cli
        print(json.dumps(import_from_cli(args.diagnostic, args.seed, args.extra_steps,
                                         args.output_root), indent=2))
    elif args.task == 'validate-diagnosis':
        from .diagnosis import apply_diagnosis
        print(json.dumps(apply_diagnosis(args.output_root, args.input, args.create_branch),
                         indent=2))
    elif args.task == 'lift-window':
        from .lift_window import run
        print(json.dumps(run(args), ensure_ascii=False, indent=2))
    elif args.task == 'contract':
        _contract_command(args)
    elif args.task == 'ledger':
        _ledger_command(args)
    elif args.task == 'archive':
        _archive_command(args)
    elif args.task == 'pool':
        _pool_command(args)
    elif args.task == 'longform':
        _longform_command(args)
    else:
        from .backend import doctor
        print(json.dumps(doctor(), indent=2))


if __name__ == '__main__':
    main()
