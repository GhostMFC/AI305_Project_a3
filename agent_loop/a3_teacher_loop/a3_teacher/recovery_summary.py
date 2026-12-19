"""只读案件汇总和准备度；隔离混读永远不产生批准事件。"""

from collections import Counter
from pathlib import Path
from .ledger import read_ledger
from .recovery_pool import read, ROOT
from .recovery_review import require


def summary(roots):
    from .recovery import status, events, result

    counts = Counter()
    cases = []
    approved = []
    for root in roots:
        rows, state = read_ledger(root)
        require(not state["tail_partial"], "账本尾未提交")
        info = status(root, rows)
        done = events(rows)
        for name, case in info["cases"].items():
            task, profile, seed = name.split("_")
            parent = root / name / "student"
            approval = {
                r["candidate"]["branch_type"]: r["candidate"]
                for r in rows
                if r["event"] == "expert_recovery_approved" and r["case_id"] == name
            }
            phase = case.get("phase", "unknown")
            kind = case.get("anomaly")
            source = "student"
            record = dict(
                experiment_id=root.name,
                parent_episode_id=str(parent),
                task=task,
                profile=profile,
                environment_seed=int(seed),
                kind=kind,
                phase=phase,
                branches=[],
            )
            if (parent.parent / "student.mp4").is_file():
                record["student_video"] = str(parent.parent / "student.mp4")
            if case.get("detect", {}).get("ok"):
                detection = result(root, done[name + "/detect"])
                record.update(first=detection["first"], disposition=detection["status"])
                if phase == "unknown" and detection["first"]:
                    phase = record["phase"] = detection["first"]["phase"]
            counts[task, profile, phase, source] += 1
            for side in ("near", "far"):
                if side not in case:
                    continue
                branch = Path(case[side]["job"]) / "branch"
                path = branch / "receipt.json"
                rec = read(path) if path.is_file() else {}
                source = "expert_recovery" if side in approval else "review_only"
                counts[task, profile, phase, source] += 1
                item = {
                    k: rec.get(k)
                    for k in (
                        "cut",
                        "done",
                        "held",
                        "replay",
                        "takeover",
                        "init_error",
                        "success",
                        "safety",
                        "cookies_in_target",
                        "L",
                        "starts",
                        "right_drift",
                        "first_delta",
                        "max_delta",
                        "error",
                    )
                }
                item.update(
                    source_type=source, side=side, branch_path=str(branch), approved=side in approval
                )
                if 'original_'+side in case:
                    old = Path(case['original_'+side]['job'])/'branch/receipt.json'
                    item['original_failure'] = dict(receipt=str(old),reason=read(old)['failure_reason'])
                export = case.get("export_" + side, {})
                if export.get("ok"):
                    directory = Path(export["job"])
                    proof = read(directory / "audit.json")
                    end = proof["recovery_end_step"]
                    item.update(
                        dataset_path=str(directory / "dataset"),
                        expert_video=str(directory / "expert.mp4"),
                        recovery_end_step=end,
                        recovery_starts=max(0, end - rec["cut"] - 49),
                        ordinary_starts=max(0, rec["steps"] - end - 49),
                    )
                if side in approval:
                    approved.append(approval[side])
                record["branches"].append(item)
            cases.append(record)
    return dict(
        cases=cases,
        approved=approved,
        training_authorized=False,
        statistics=[
            dict(task=t, profile=p, phase=h, source=s, count=n) for (t, p, h, s), n in counts.items()
        ],
    )


def quarantine(roots, dest, total, regression):
    from .recovery_data import check, mix
    from .recovery_sim.verification import audit
    from .recovery import events, result

    records = []
    for case in summary(roots)["cases"]:
        root = ROOT / case["experiment_id"]
        parent = Path(case["parent_episode_id"])
        name = parent.parent.name
        rows, _ = read_ledger(root)
        done = events(rows)
        freeze = done.get(name + '/held_review') or done.get(name + '/mechanical')
        if not freeze or not freeze['ok']:
            continue
        frozen = result(root, freeze)
        require(frozen["approved"] is False and not done[name + "/vision"]["ok"], "非机械复核")
        # 仅复核双支均可读的父案。单支仍保留原始证据，不补造审批。
        valid = [x for x in case["branches"] if x.get("dataset_path") and not x["approved"]]
        if len(valid) != 2:
            continue
        for item in valid:
            branch = Path(item["branch_path"])
            dataset = Path(item["dataset_path"])
            side = item["side"]
            rec = read(branch / "receipt.json")
            evidence = audit(parent, branch)
            require(
                evidence["ok"] and rec["cut"] == frozen[side]["step"] and check(branch, dataset)["ok"],
                "隔离数据重核不符",
            )
            records.append(
                dict(
                    source_type="mechanical_quarantine",
                    experiment_id=root.name,
                    parent_episode_id=str(parent),
                    parent_checkpoint=rec["model"],
                    task=rec["task"],
                    profile=rec["profile"],
                    environment_seed=rec["seed"],
                    inference_seed=rec["seed"],
                    branch_id=f"{name}_{side}",
                    branch_type=side,
                    branch_step=rec["cut"],
                    first_error_step=None,
                    failure_phase=frozen['failure_phase'],
                    completed_batches_before_takeover=len(rec["done"]) // 5,
                    delivered_before_takeover=len(rec["done"]),
                    held_before_takeover=len(rec["held"]),
                    recovery_end_step=evidence["recovery_end_step"],
                    expert_suffix_length=rec["L"],
                    legal_starts=rec["starts"],
                    physics_verification=evidence,
                    final_success=rec["success"],
                    safety_termination=rec["safety"],
                    approval_id=None,
                    dataset_path=str(dataset),
                    branch_path=str(branch),
                )
            )
    require(records, "没有两支均通过物理与读取检查的隔离案件")
    return mix(records, dest, total, regression)
