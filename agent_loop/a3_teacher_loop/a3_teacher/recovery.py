"""Agent Loop 数据生产子流程；不持有任何训练调用。"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime
from .ledger import Ledger, read_ledger
from .recovery_pool import MODEL, ROOT, register, read, write, scene, model_registry, now_text


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def events(rows):
    return {r["node"]: r for r in rows if r["event"] == "recovery_finished"}


def work(root, row):
    return root / "jobs" / row["attempt_id"]


def result(root, row):
    return read(work(root, row) / "result.json")


def status(root, rows):
    plan = read(root / "collection.json")
    done = events(rows)
    if not any(
        r["event"] == "recovery_registered"
        and r["contract_id"] == root.name
        and r["receipt"] == str(root / "collection.json")
        for r in rows
    ):
        raise ValueError("未登记合同")
    starts = [r for r in rows if r["event"] == "recovery_started"]
    finished = {r["attempt_id"]: r for r in rows if r["event"] == "recovery_finished"}
    active = [r for r in starts if r["attempt_id"] not in finished]
    approved = [r["candidate"] for r in rows if r["event"] == "expert_recovery_approved"]
    used = sum(finished.get(r["attempt_id"], r)["requests"] for r in starts)
    count = sum(r["node"].endswith("/vision") for r in starts)
    # 修复诊断也计入额度；并行诊断保守多算，报告再按时间并集核算。
    diagnostics = sum(read(p)['seconds'] for p in (root/'diagnostics').glob('*/end.json'))
    seconds = plan['registration_seconds'] + sum(r['seconds'] for r in finished.values()) + diagnostics
    info = dict(
        experiment=str(root),
        seq=len(rows),
        training=False,
        requests=used,
        parents_reserved=count,
        seconds=seconds,
        approved=len(approved),
        cases={},
        next=None,
        active=active,
        limits=plan["limits"],
    )
    for name in plan["cases"]:
        old_vision = done.get(name + '/vision')
        vision_artifact = work(root, old_vision) / 'result.json' if old_vision else None
        disposition = read(vision_artifact) if vision_artifact and vision_artifact.is_file() else {}
        mechanical = (plan.get('mechanical_review') and old_vision and not old_vision['ok']
                      and disposition.get('assessment') not in ('insufficient_evidence', 'no_anomaly_observed')
                      and not disposition.get('host_only'))
        prior = done.get(name + '/mechanical')
        held_review = (mechanical and prior and not prior['ok'] and
                       not (work(root,prior)/'result.json').exists() and
                       not any(r['node'] in (name+'/near',name+'/far') for r in starts))
        held_review = held_review or name+'/held_review' in done
        case = info["cases"][name] = {}
        for stage in [
            "capture",
            "detect",
            "vision",
            "mechanical",
            "held_review",
            "near",
            "export_near",
            "far",
            "export_far",
        ]:
            if stage == 'held_review' and not held_review:
                continue
            if stage == "mechanical" and not mechanical:
                continue
            node = name + "/" + stage
            if (
                stage == "vision"
                and node not in done
                and (used >= plan["limits"]["requests"] or count >= plan["limits"]["parents"])
            ):
                case["review"] = "预算不足"
                break
            if stage in ('near', 'far') and held_review and node in done and not done[node]['ok']:
                old = work(root, done[node]); receipt = old/'branch/receipt.json'
                if receipt.exists() and 'batch phase timeout' in str(read(receipt).get('failure_reason')):
                    case['original_'+stage] = dict(ok=False, job=str(old))
                    node = name + '/repair_' + stage
            if stage.startswith('export') and not case[stage[7:]]['ok']:
                continue
            if node not in done:
                info["next"] = info["next"] or node
                break
            row = done[node]
            case[stage] = dict(ok=row["ok"], job=str(work(root, row)))
            if not row["ok"]:
                case[stage]["reason"] = read(Path(row["receipt"])).get("reason")
                if stage == "vision" and mechanical:
                    continue
                if stage == 'mechanical' and held_review and case.get('anomaly') in ('incomplete_delivery','misaligned'):
                    continue
                if stage in ("capture", "detect", "vision", "mechanical", 'held_review'):
                    break
                continue
            if stage == "detect":
                det = result(root, row)
                case["anomaly"] = (det.get("first") or {}).get("kind")
                if det["status"] != "anomaly" or det["first"].get("c") is None:
                    case["disposition"] = det["status"] if det["status"] != "anomaly" else "review"
                    break
            if stage in ("vision", "mechanical", 'held_review'):
                v = result(root, row)
                case["points"] = [v[s]["step"] for s in ("near", "far")]
                case["phase"] = v["failure_phase"]
            if (
                stage.startswith("export")
                and not mechanical
                and plan["auto_approve"]
                and not any(a["approval_id"] == row["attempt_id"] for a in approved)
            ):
                info["next"] = info["next"] or name + "/approve_" + stage[7:]
                break
    if not info["next"] and approved:
        if "pool/mix" not in done:
            info["next"] = "pool/mix"
        elif done["pool/mix"]["ok"]:
            info["ready"] = str(work(root, done["pool/mix"]) / "mixed")
    if active:
        info['next'] = None
        # 只报告原启动身份，不把 PID 重用误认为同一个任务。
        info['workers'] = []
        for entry in active:
            start = work(root, entry) / 'started.json'
            if not start.is_file():
                info['workers'].append({'state': 'no_worker_receipt', 'node': entry['node']})
                continue
            worker = read(start)
            try:
                fields = Path(f"/proc/{int(worker['pid'])}/stat").read_text().rsplit(')', 1)[1].split()
                matched = (worker['ticks'] == fields[19] and fields[0] != 'Z' and
                           worker['boot'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip())
            except OSError:
                matched = False
            info['workers'].append(dict(node=entry['node'], pid=worker['pid'], verified_live=matched))
    return info


def process(root, ledger, node, info):
    from .recovery_review import approve

    case, stage = node.split("/")
    done = events(ledger.rows)
    plan = read(root / "collection.json")
    if model_registry(MODEL) != plan["model"]:
        raise ValueError("父模型身份变化")
    if stage.startswith("approve_"):
        if os.getenv("A3_EXPERT_APPROVAL") != "1":
            raise PermissionError("未启用规则批准")
        approve(ledger, case, stage[8:])
        return
    left = plan["limits"]["seconds"] - info["seconds"]
    if left < 2:
        raise TimeoutError("实验额度耗尽")
    attempt = stamp()
    job = root / "jobs" / attempt
    job.mkdir(parents=True)
    (root / case).mkdir(exist_ok=True)
    budget = min(2, plan["limits"]["requests"] - info["requests"]) if stage == "vision" else 0
    launch = dict(
        node=node,
        attempt_id=attempt,
        supervisor=os.getpid(),
        time=now_text(),
        requests=budget,
        release=str(Path(__file__).resolve()),
        total=plan["total"],
        regression=plan["regression"],
    )
    if stage in ('near','far','repair_near','repair_far'):
        frozen = done.get(case+'/held_review') or done.get(case+'/mechanical') or done[case+'/vision']
        side = stage.removeprefix('repair_')
        launch['point'] = result(root, frozen)[side]
        if stage != side:
            prior = work(root,done[case+'/'+side])
            if read(prior/'launch.json')['point'] != launch['point']:
                raise ValueError('修复复跑不得更换分叉点')
            launch['previous_failure'] = str(prior)
    if stage.startswith('export_'):
        branch = done.get(case+'/repair_'+stage[7:]) or done[case+'/'+stage[7:]]
        launch['branch'] = str(work(root,branch)/'branch')
    write(job / "launch.json", launch)
    ledger.add(
        "recovery_started",
        contract_id=root.name,
        node=node,
        attempt_id=attempt,
        requests=budget,
        receipt=str(job / "launch.json"),
    )
    begin = time.monotonic()
    code = 1
    reason = None
    requests = budget
    try:
        if stage == "vision":
            from .recovery_vision import serve

            v = serve(root / case / "student", result(root, done[case + "/detect"]), job, budget)
            requests = v["requests"]
            code = 0 if v["approved"] else 2
            reason = v.get("reason")
        else:
            with (job / "log").open("x") as log:
                proc = subprocess.run(
                    [sys.executable, "-Bu", "-m", "a3_teacher.recovery_worker", str(job)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=left,
                    stdin=subprocess.DEVNULL,
                )
            code = proc.returncode
            if code:
                reason = (
                    read(job / "failure.json")["trace"][-500:]
                    if (job / "failure.json").is_file()
                    else "见进程日志"
                )
    except Exception as exc:
        reason = repr(exc)
        code = 1
    seconds = time.monotonic() - begin if stage.removeprefix('repair_') in ('capture','near','far') else 0
    paths = [job / "result.json"] if code == 0 else []
    if stage == "capture" and not code:
        paths.extend((root / case / "student").iterdir())
    if stage == "vision" and not code:
        paths.extend(job.glob("*.json"))
    receipt = dict(
        attempt_id=attempt,
        node=node,
        seconds=seconds,
        requests=requests,
        ok=code == 0,
        exit=code,
        time=now_text(),
        reason=reason,
        teacher_artifact_snapshot={str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in paths},
    )
    write(job / "exit.json", receipt)
    finish(ledger, job)


def finish(ledger, job):
    rec = read(job / "exit.json")
    rec.pop("time")
    ledger.add("recovery_finished", receipt=str(job / "exit.json"), **rec)


def manage(args, root):
    import fcntl

    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".pool.lock").open("a+") as lock, Ledger(root) as ledger:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not ledger.rows:
            if args.action != "run" or not args.scene:
                raise ValueError("需要预登记场景")
            # 同轮按合同预留上限，串行执行，不允许通过更换任务号叠加额度。
            existing = [read(p) for p in ROOT.glob("*/collection.json")]
            if (
                sum(len(p["cases"]) for p in existing) + len(args.scene) > 24
                or sum(p["limits"]["parents"] for p in existing) + args.parents > 12
                or sum(p["limits"]["requests"] for p in existing) + args.requests > 12
                or sum(p["limits"]["seconds"] for p in existing) + args.seconds > 28800
            ):
                raise ValueError("超出纠正活动剩余总预算")
            begin = time.monotonic()
            limits = dict(requests=args.requests, parents=args.parents, seconds=args.seconds)
            plan = register(root, args.scene, args.model, limits, os.getenv("A3_EXPERT_APPROVAL") == "1")
            plan.update(
                mechanical_review=args.mechanical_review,
                registration_seconds=time.monotonic() - begin,
                total=args.total,
                regression=args.regression,
            )
            write(root / "collection.json", plan)
            ledger.add(
                "experiment_registered",
                purpose=plan["purpose"],
                contract=root.name,
                contract_id=root.name,
            )
            ledger.add(
                "recovery_registered", contract_id=root.name, receipt=str(root / "collection.json")
            )
        plan = read(root / "collection.json")
        if args.scene and (list(plan["cases"]) != args.scene or plan["model"]["path"] != args.model):
            raise ValueError("不同采集身份")
        info = status(root, ledger.rows)
        for r in info["active"]:
            job = work(root, r)
            if not (job / "exit.json").exists():
                raise RuntimeError(f"退出未知，禁止重复提交 {job}")
            finish(ledger, job)
        info = status(root, ledger.rows)
        if args.action == "bridge":
            if args.seq != info["seq"] or not (info["next"] or "").endswith("/vision"):
                raise PermissionError("不是当前视觉授权")
            process(root, ledger, info["next"], info)
            return
        while info["next"] and not info["next"].endswith("/vision"):
            process(root, ledger, info["next"], info)
            info = status(root, ledger.rows)
        return info


def remote(args, root, *, visual_runner=None):
    import shlex

    if not re.fullmatch(r"\d{8}_\d{6}", args.release):
        raise ValueError("发布目录不合法")
    base = "/home/USER/TEAM/projects/AgentProject"
    prefix = f"cd {base} && export PYTHONPATH=a3_teacher_loop/releases/{args.release} CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 A3_RECOVERY={int(os.getenv('A3_RECOVERY') == '1')} A3_EXPERT_APPROVAL={int(os.getenv('A3_EXPERT_APPROVAL') == '1')} && "

    def cmd(action, *extra):
        return [
            "ssh",
            "-o",
            "BatchMode=yes",
            "ai305-group5",
            prefix
            + shlex.join(
                [".venv/bin/python", "-Bu", "-m", "a3_teacher", "recovery", action, root.name, *extra]
            ),
        ]

    if args.action in ("status", "summary", "quarantine", "pool"):
        extra = ["--total", str(args.total)]
        if args.regression:
            extra.append("--regression")
        for other in args.include:
            extra += ["--include", other]
        return json.loads(subprocess.check_output(cmd(args.action, *extra)))
    options = [
        "--model",
        args.model,
        "--total",
        str(args.total),
        "--seconds",
        str(args.seconds),
        "--requests",
        str(args.requests),
        "--parents",
        str(args.parents),
    ]
    if args.regression:
        options += ["--regression"]
    if args.mechanical_review:
        options += ["--mechanical-review"]
    for s in args.scene:
        options += ["--scene", s]
    action = args.action
    while True:
        # 服务器脱离 SSH 持久监督；连接断开后可查原 PID 与退出回执。
        info = json.loads(subprocess.check_output(cmd(action, *options)))
        print(json.dumps(info, ensure_ascii=False), flush=True, file=sys.stderr)
        if not (info.get("next") or "").endswith("/vision"):
            return info
        from .recovery_vision import client

        local = Path("recovery_sessions") / root.name / stamp()
        local.mkdir(parents=True)
        with subprocess.Popen(
            cmd("bridge", "--seq", str(info["seq"])),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf8",
        ) as proc:
            try:
                runner = visual_runner
                if args.host_handoff and runner is None:
                    from .recovery_dsh_receipt import wait_for_child
                    print(f'DSH 子 Agent 交接目录：{local.resolve()}', file=sys.stderr, flush=True)
                    runner = lambda request: wait_for_child(local, request, args.host_handoff, timeout=300)
                client(proc, local, min(2, info["limits"]["requests"] - info["requests"]), runner=runner)
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("视觉桥中断，先核查账本")
        action = "resume"
        options = []


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=["status", "run", "resume", "bridge", "supervise", "summary", "quarantine", "pool", "doctor"],
    )
    p.add_argument("--include", action="append", default=[])
    p.add_argument("experiment", nargs="?")
    p.add_argument("--release")
    p.add_argument('--host-handoff', metavar='DSH_PARENT_SESSION',
                   help='可选：等待本机同一 DSH 主干启动真实视觉子会话')
    p.add_argument("--scene", action="append", default=[])
    p.add_argument("--model", default=MODEL.as_posix())
    p.add_argument("--requests", type=int, default=12)
    p.add_argument("--parents", type=int, default=12)
    p.add_argument("--seconds", type=int, default=28800)
    p.add_argument("--total", type=int, default=640)
    p.add_argument("--regression", action="store_true")
    p.add_argument("--seq", type=int)
    p.add_argument(
        "--mechanical-review", action="store_true", help="视觉失败时只允许机械隔离实验，不批准"
    )
    args = p.parse_args(argv)
    if args.host_handoff is not None and (not args.release or args.action not in ('run', 'resume')
            or not re.fullmatch(r'(?:session-)?[0-9a-f-]{36}', args.host_handoff)
            or args.host_handoff != os.getenv('DSH_SESSION_ID')):
        p.error('宿主交接只能由本机 DSH 主干用于远端 run/resume')
    enabled = os.getenv("A3_RECOVERY") == "1"
    if args.action == 'doctor':
        from .role_access import TEACHER_MODEL
        # CLI 不读凭据：没有注入宿主回调即不可用。
        print(json.dumps(dict(enabled=enabled, route='/'.join(TEACHER_MODEL), configured=False,
                              status='unavailable', network_tested=False, requests=0, training=False)))
        return
    if args.action == "status" and not args.experiment:
        print(json.dumps(dict(enabled=enabled, training=False)))
        return
    if not re.fullmatch(r"\d{8}_\d{6}", args.experiment or ""):
        p.error("需要上海日期_时间")
    for s in args.scene:
        scene(s)
    root = ROOT / args.experiment
    if args.action not in ("summary", "status") and not enabled:
        raise PermissionError("纠正生产关闭")
    if not 16 <= args.total <= 699044:
        p.error("样本总量须介于16与699044")
    if any(not re.fullmatch(r"\d{8}_\d{6}", x) for x in args.include):
        p.error("无效实验编号")
    roots = [root] + [ROOT / x for x in args.include]
    if len(set(roots)) != len(roots):
        p.error("重复实验")
    if args.release:
        if args.action in ("bridge", "supervise"):
            p.error("不开放内部动作")
        info = remote(args, root)
    elif args.action == "status":
        rows, state = read_ledger(root)
        if state["tail_partial"]:
            raise ValueError("账本存在未提交尾行")
        info = status(root, rows)
    elif args.action in ("summary", "quarantine", "pool"):
        from .recovery_summary import summary, quarantine
        from .course_train import recovery_preflight

        if args.action == "summary":
            info = summary(roots)
        else:
            import contextlib

            os.environ.update(CUDA_VISIBLE_DEVICES="", HF_DATASETS_CACHE=str(root / "cache"))
            dest = root / (args.action + "_" + stamp())
            with contextlib.redirect_stdout(sys.stderr):
                fn = quarantine if args.action == "quarantine" else recovery_preflight
                info = fn(roots, dest, args.total, args.regression)
    elif args.action == "bridge":
        manage(args, root)
        return
    elif args.action == "supervise":
        log = root / "supervision" / str(args.seq)
        args.action = "run" if args.scene else "resume"
        try:
            info = manage(args, root)
            write(log / "out.json", info)
        finally:
            write(
                log / "exit.json",
                dict(time=now_text(), pid=os.getpid(), ok=(log / "out.json").is_file()),
            )
        return
    else:
        folder = root / "supervision" / stamp().replace("_", "")
        folder.mkdir(parents=True)
        cmd = [
            sys.executable,
            "-Bu",
            "-m",
            "a3_teacher",
            "recovery",
            "supervise",
            *argv[1:],
            "--seq",
            folder.name,
        ]
        with (folder / "log").open("x") as log:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            write(folder / "pid.json", dict(pid=proc.pid, time=now_text(), command=cmd))
            if proc.wait():
                raise RuntimeError(f"监督退出异常，查看 {folder}/log")
        info = read(folder / "out.json")
    print(json.dumps(info, ensure_ascii=False))
