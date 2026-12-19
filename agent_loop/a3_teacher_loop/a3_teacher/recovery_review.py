"""由账本写端复核原始证据；不接受调用方自报的成功和资格。"""

import os
from pathlib import Path
from .recovery_pool import ROOT, MODEL, read, scene, model_registry
from .ledger import read_ledger


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reconstruct(root, rows, case, side, *, deep):
    from .recovery import events, work, result
    from .recovery_sim.detection import detect
    from .recovery_sim.verification import audit
    from .recovery_vision import validate
    from .recovery_data import check

    require(
        root.resolve() == root and root.parent == ROOT and side in ("near", "far"), "未授权路径或分支"
    )
    plan = read(root / "collection.json")
    spec = plan["cases"][case]
    parent = root / case / "student"
    require(
        plan["purpose"] == "failure_learning"
        and plan["training"] is False
        and plan["auto_approve"] is True
        and plan["contract_id"] == root.name
        and plan["model"] == model_registry(MODEL)
        and spec["model"] == str(MODEL)
        and all(spec[k] == v for k, v in scene(case).items()),
        "专池或父模型身份不符",
    )
    registry = [r for r in rows if r["event"] == "recovery_registered"]
    require(
        len(registry) == 1
        and registry[0]["receipt"] == str(root / "collection.json")
        and registry[0]["contract_id"] == root.name,
        "采集授权缺失",
    )
    done = events(rows)
    stages = ["capture", "detect", "vision", side, "export_" + side]
    chain = [done[case + "/" + stage] for stage in stages]
    last = registry[0]["seq"]
    for r in chain:
        job = work(root, r)
        require(
            job.resolve() == job
            and job.parent == root / "jobs"
            and r["receipt"] == str(job / "exit.json")
            and r["ok"] is True
            and read(job / "exit.json")["exit"] == 0
            and r.get("teacher_artifact_snapshot"),
            "未验证的执行记录",
        )
        starts = [
            a for a in rows if a["event"] == "recovery_started" and a["attempt_id"] == r["attempt_id"]
        ]
        require(
            len(starts) == 1
            and starts[0]["contract_id"] == root.name
            and last < starts[0]["seq"] < r["seq"],
            "审批链乱序",
        )
        last = r["seq"]
    meta = read(parent / "meta.json")
    precision = read(parent.parent / "precision.json")
    require(
        meta == result(root, chain[0])
        and all(meta[k] == spec[k] for k in ("task", "profile", "seed", "model"))
        and meta["mode"] == "failure_learning"
        and meta["inference_seed"] == spec["seed"]
        and not meta["score"]["success"]
        and meta["verification"] == "passed"
        and precision["autocast"] is False
        and precision["flow"] == 25
        and precision["chunk"] == precision["execute"] == 50
        and precision["evidence"][0]["expert_projection_dtypes"] == {"torch.float32": 155},
        "学生身份不符",
    )
    import json

    anomaly = json.loads(json.dumps(detect(parent), allow_nan=False))
    require(anomaly["status"] == "anomaly" and anomaly == result(root, chain[1]), "首次异常复核失败")
    vision = validate(parent, anomaly, work(root, chain[2]))
    point = vision[side]
    require(
        vision["approved"]
        and 0 < vision["requests"] == chain[2]["requests"]
        and 0 < vision["far"]["step"] < vision["near"]["step"],
        "诊断未完成，或学生前缀为空",
    )
    branch = work(root, chain[3]) / "branch"
    export = work(root, chain[4])
    dataset = export / "dataset"
    rec = read(branch / "receipt.json")
    require(
        rec == result(root, chain[3])
        and rec["parent"] == str(parent)
        and rec["side"] == side
        and rec["cut"] == point["step"]
        and sorted(rec["done"]) == sorted(point["done"])
        and rec["held"] == point["held"]
        and rec["force_at"] == rec["cut"] + 1,
        "分叉绑定错误",
    )
    proof = audit(parent, branch)
    require(proof["ok"] and proof == read(export / "audit.json"), "物理复核失败")
    loaded = result(root, chain[4])
    length = rec["L"]
    require(
        loaded["ok"] is True
        and loaded["frames"] == length >= 50
        and loaded["padding"] is False
        and loaded["dataset_path"] == str(dataset)
        and loaded["branch_path"] == str(branch),
        "加载回执错误",
    )
    if deep:
        again = check(branch, dataset)
        require(
            again["ok"]
            and again["frames"] == length
            and again["probe_starts"] == loaded["probe_starts"],
            "重新加载不符",
        )
    approval = chain[4]["attempt_id"]
    bid = f"{root.name}_{case}_{side}"
    candidate = dict(
        stage="S4",
        source="expert_" + bid,
        source_type="expert_recovery",
        experiment_id=root.name,
        parent_episode_id=str(parent),
        parent_checkpoint=str(MODEL),
        task=spec["task"],
        profile=spec["profile"],
        environment_seed=spec["seed"],
        inference_seed=meta["inference_seed"],
        branch_id=bid,
        branch_type=side,
        branch_step=rec["cut"],
        first_error_step=vision["first_error_step"],
        failure_phase=vision["failure_phase"],
        completed_batches_before_takeover=len(rec["done"]) // 5,
        delivered_before_takeover=len(rec["done"]),
        held_before_takeover=len(rec["held"]),
        recovery_end_step=proof["recovery_end_step"],
        expert_suffix_length=length,
        legal_starts=length - 49,
        physics_verification=proof,
        final_success=rec["success"],
        safety_termination=rec["safety"],
        approval_id=approval,
        dataset_path=str(dataset),
        branch_path=str(branch),
        path=str(dataset),
        episode_count=1,
        frame_count=length,
        teacher_approval=dict(experiment=str(root), case_id=case, approval_id=approval),
    )
    return candidate


def approve(ledger, case, side):
    c = reconstruct(ledger.root, ledger.rows, case, side, deep=False)
    ledger.add(
        "expert_recovery_approved",
        approval_id=c["approval_id"],
        attempt_id=c["approval_id"],
        case_id=case,
        node=case + "/export_" + side,
        dataset_path=c["path"],
        candidate=c,
    )


def authorize(ledger, row):
    require(os.getenv("A3_EXPERT_APPROVAL") == "1" and os.getenv("A3_RECOVERY") == "1", "规则审批已关闭")
    case = row["case_id"]
    side = row["candidate"]["branch_type"]
    from .recovery import events, work
    vision_event = events(ledger.rows).get(case + '/vision')
    require(vision_event is not None, '缺少视觉执行事件')
    vision = read(work(ledger.root, vision_event) / 'result.json')
    require(vision.get('host_call_ids') and vision['host_call_ids'] == vision.get('call_ids'),
            '新审批必须有真实宿主子 Agent 回执')
    c = reconstruct(ledger.root, ledger.rows, case, side, deep=True)
    require(
        c == row["candidate"]
        and c["approval_id"] == row["approval_id"] == row["attempt_id"]
        and row["node"] == case + "/export_" + side
        and c["path"] == row["dataset_path"],
        "申报数据与证据不一致",
    )
    dataset = Path(c["path"])
    files = [p for p in dataset.rglob("*") if p.is_file()]
    row["dataset_files"] = sorted(map(str, files))
    files.extend(Path(c["branch_path"]).glob("*"))
    files.extend([dataset.parent / "audit.json", ledger.root / case / "precision.json"])
    require(all(p.resolve() == p and p.is_file() for p in files), "拒绝外部或链接产物")
    row["teacher_artifact_snapshot"] = {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in files}


def validate_candidate(root, rows, row):
    a = row["teacher_approval"]
    matches = [
        r
        for r in rows
        if r["event"] == "expert_recovery_approved" and r["approval_id"] == a["approval_id"]
    ]
    require(
        len(matches) == 1
        and matches[0]["candidate"] == row
        and matches[0].get("teacher_artifact_snapshot"),
        "无对应真实审批",
    )
    require(
        reconstruct(root, rows, a["case_id"], row["branch_type"], deep=False) == row,
        "候选清单与实际证据不符",
    )


def candidates(root):
    from .course_manifest import _validate_s4_approval

    rows, state = read_ledger(root)
    require(not state["tail_partial"], "账本未提交")
    candidates = [r["candidate"] for r in rows if r["event"] == "expert_recovery_approved"]
    for row in candidates:
        _validate_s4_approval(row)
    require(len({r["branch_id"] for r in candidates}) == len(candidates), "重复分支")
    return candidates
