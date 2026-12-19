"""独立开发采集池：不复用课程失败池或历史评测场景。"""

import json
import os
from pathlib import Path
from .contract import model_registry, now_text

RUNS = Path("/data/PROJECT/runs")
BASE = RUNS / "independent/20261218_005006"
MODEL = BASE / "train/checkpoints/043691/pretrained_model"
ROOT = RUNS / "agent_loop/recovery"
KEYS = (
    "source_bin_position",
    "target_bin_position",
    "target_bin_quaternion",
    "cookie_positions",
    "cookie_quaternions",
)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, data):
    # 同盘原子发布，不替换已存在的产物。
    import tempfile

    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.link(f.name, path)
    Path(f.name).unlink()


def ident(x):
    return json.dumps([x[k] for k in KEYS])


def scene(name):
    task, profile, seed = name.split("_")
    if task not in ("2x5", "2x10") or profile not in ("basic", "medium", "advanced"):
        raise ValueError("仅支持六组标准任务")
    if (
        not seed.isascii()
        or not seed.isdigit()
        or not 84190000 <= int(seed) <= 84199999
        or str(int(seed)) != seed
    ):
        raise ValueError("种子不在纠正专池 84190000–84199999")
    return dict(task=task, profile=profile, seed=int(seed))


def isolation():
    # 继承 231241 核查，增加历史开发采集初态及已分配场景。
    manifest = read(BASE / "manifest.json")
    blocked = set()
    scenes = set()
    sources = {}
    panels = {}
    for p in (RUNS / "independent").glob("*/panel_manifest.json"):
        panel = read(p)
        seeds = {int(s) for d in panel["panel"].values() for a in d.values() for s in a}
        blocked.update(seeds)
        panels[str(p)] = len(seeds)
        for group in panel.get("groups", []):
            for seed, x in group.get("candidates", {}).items():
                blocked.add(int(seed))
                if all(k in x for k in KEYS):
                    scenes.add(ident(x))
    for v in manifest["source_offsets"]:
        p = Path(v["path"])
        n = full = 0
        with (p / "a3_episode_metadata.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                x = row["randomization"]
                n += 1
                blocked.add(int(row["seed"]))
                if all(k in x for k in KEYS):
                    scenes.add(ident(x))
                    full += 1
        if (p / "collection_manifest.json").exists():
            blocked.update(map(int, read(p / "collection_manifest.json").get("holdout_seeds", [])))
        sources[str(p)] = [n, full]
    for p in (RUNS / "independent").glob("*/capture/plan.json"):
        for seed, x in read(p)["resets"].items():
            blocked.add(int(seed))
            scenes.add(ident(x))
    if (
        len(manifest["selected_episodes"]) != 940
        or len(sources) < 11
        or len(panels) < 4
        or not {int(x["seed"]) for x in manifest["selected_episodes"]} <= blocked
    ):
        raise ValueError("父数据或保留面板不完整")
    return (
        blocked,
        scenes,
        dict(sources=sources, panels=panels, excluded=len(blocked), initial_states=len(scenes)),
    )


def reset(spec):
    from .recovery_sim.capture import bench

    b = bench(spec["task"], spec["profile"])
    seed = spec["seed"]
    env = b.create_env(render_cameras=False)
    try:
        options = dict(
            randomize_cookies=b.randomize_cookies,
            randomize_boxes=b.randomize_boxes,
            randomize_source_bin=b.randomize_boxes,
            randomize_target_bin=b.randomize_boxes,
            source_bin_noise_m=b.source_bin_noise_m,
            target_bin_noise_m=b.target_bin_noise_m,
            target_bin_yaw_noise_rad=b.target_bin_yaw_noise_rad,
            randomization_profile=b.profile,
            randomization_settings=b.randomization_settings,
            appearance_seed=seed,
        )
        obs, info = env.reset(seed=seed, options=options)
        if info["seed"] != seed or info["cookies_in_target"] or obs["safety_stop"]:
            raise ValueError("无效初始状态")
        return env.randomization_metadata
    finally:
        env.close()


def register(root, names, model, limits, approve):
    specs = {name: scene(name) for name in names}
    if not 1 <= len(names) <= 24 or len(specs) != len(names) or model != str(MODEL):
        raise ValueError("场景重复、超限或非已验收父模型")
    if not (
        0 <= limits["requests"] <= 12 and 0 <= limits["parents"] <= 12 and 0 < limits["seconds"] <= 28800
    ):
        raise ValueError("超出本轮授权")
    if (
        read(BASE / "training_verified.json")["status"] != "verified"
        or not read(MODEL / "a3_training_precision.json")["fp32_expert"]
    ):
        raise ValueError("缺父模型验收")
    blocked, scenes, report = isolation()
    for p in ROOT.glob("*/collection.json"):
        for old in read(p)["cases"].values():
            blocked.add(old["seed"])
            scenes.add(ident(old["reset"]))
    for item in specs.values():
        if item["seed"] in blocked:
            raise ValueError("场景已使用或受保护")
        blocked.add(item["seed"])
        item.update(model=model, reset=reset(item))
        key = ident(item["reset"])
        if key in scenes:
            raise ValueError("与已有初始场景重叠")
        scenes.add(key)
    return dict(
        contract_id=root.name,
        purpose="failure_learning",
        created=now_text(),
        cases=specs,
        limits=limits,
        model=model_registry(MODEL),
        isolation=report,
        auto_approve=approve,
        training=False,
        protocol="course-v1",
        instruction="Fill the target box.",
    )
