"""Linux 节点执行器。一次进程只做一个节点，仿真前才选卡。"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from .recovery_pool import read, write, now_text


def devices(stage):
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        OPENBLAS_NUM_THREADS="2",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
    )
    if stage not in ("capture", "near", "far"):
        return {}
    query = "index,memory.used,memory.free,utilization.gpu"
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"], text=True
    )
    cards = [list(map(int, s.split(","))) for s in raw.splitlines()]
    minimum = 20480 if stage == "capture" else 6144
    valid = [r for r in cards if r[2] >= minimum]
    print(now_text(), cards, flush=True)
    if not valid:
        raise RuntimeError("无足够余量GPU，未启动")
    g = str(min(valid, key=lambda r: (r[1], r[3], r[0]))[0])
    os.environ.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=g,
        MUJOCO_GL="egl",
        MUJOCO_EGL_DEVICE_ID=g,
        PYOPENGL_PLATFORM="egl",
        A3_SMOLVLA_SDPA="1",
    )
    return dict(
        query=query,
        gpus=cards,
        physical=g,
        CUDA_VISIBLE_DEVICES=g,
        EGL=g,
        logical="cuda:0" if stage == "capture" else "EGL only",
    )


def movie(folder, dest, offset):
    import av, numpy as np
    from PIL import Image, ImageDraw

    left, right = [np.load(folder / (k + ".npy"), mmap_mode="r") for k in ("front", "left_wrist")]
    with av.open(str(dest), "w") as out:
        stream = out.add_stream("libx264", rate=20)
        stream.width = 512
        stream.height = 256
        stream.pix_fmt = "yuv420p"
        stream.thread_count = 2
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            image = Image.fromarray(np.concatenate([a, b], axis=1))
            ImageDraw.Draw(image).text(
                (4, 4), f"before {offset + i}", fill="white", stroke_width=1, stroke_fill="black"
            )
            out.mux(stream.encode(av.VideoFrame.from_image(image)))
        out.mux(stream.encode())


def execute(job):
    root = job.parent.parent
    request = read(job / "launch.json")
    node = request["node"]
    case, stage = node.split("/")
    if stage in ('repair_near','repair_far'):
        original = Path(request['previous_failure'])
        if (original.parent != root/'jobs' or read(original/'exit.json')['ok'] or
                read(original/'launch.json')['point'] != request['point']):
            raise ValueError('控制器回归必须使用原失败点')
        stage = stage.removeprefix('repair_')
    folder = root / case
    parent = folder / "student"
    os.environ["HF_DATASETS_CACHE"] = str(root / "cache")
    # 检测可能渲染原片，导出会写专家视频和数据；不能只防采集。
    writes_large = (stage in ('capture', 'near', 'far') or stage.startswith('export_')
                    or stage == 'detect' and not (folder / 'student.mp4').exists())
    if writes_large and shutil.disk_usage(root).free < 30 * 1024**3:
        raise RuntimeError('数据盘不足30GiB，拒绝生成新视频、轨迹或导出')
    write(job / "device.json", devices(stage))
    if node == "pool/mix":
        from .course_train import recovery_preflight

        result = recovery_preflight([root], job / "mixed", request["total"], request["regression"])
        if not result["ok"]:
            raise ValueError(result)
        return result
    spec = read(root / "collection.json")["cases"][case]
    if stage == "capture":
        from .recovery_sim.capture import capture

        return capture(parent, spec)
    if stage == "detect":
        from .recovery_sim.detection import detect

        result = detect(parent)
        if not (folder / "student.mp4").exists():
            movie(parent, job / "student.mp4", 0)
            os.link(job / "student.mp4", folder / "student.mp4")
        return result
    if stage == 'held_review':
        from .recovery_sim.detection import detect
        from .recovery_vision.points import candidates
        import numpy as np
        a = detect(parent); f = a['first']; hit = f['hit']; held = f['held']
        if (f['kind'] not in ('incomplete_delivery','misaligned') or len(held)!=5 or
                hit is None or not f['stable'] or f['lost'] or f['dual_ratio'] < .99):
            raise ValueError('没有高置信度持五放置失败证据')
        safe = candidates(parent, a)
        with np.load(parent/'steps.npz') as d:
            z = d['cookie_pos'][:,held,2].min(1) - d['box_pos'][:,2]
            keys = [t for t,v in safe.items() if v['held']==held and t<=hit-16 and z[t]>=.075]
            near = max(keys, default=-1); far = near-50
            if far not in keys or not all(t in safe and safe[t]['held']==held for t in range(far,near+1)):
                raise ValueError('无连续持五高位窗口')
            def point(t, side):
                return dict(step=t,side=side,**safe[t],chunk=int(d['chunk'][t]),chunk_start=int(d['chunk_start'][t]),
                            columns=d['columns'][t].tolist(),min_center_z=float(z[t]),reason='held_five_before_box_contact')
            return dict(near=point(near,'near'),far=point(far,'far'),approved=False,first_error_step=None,
                        suspected_contact=hit,failure_phase='place',review_only=True)
    if stage == "mechanical":
        from .recovery_sim.detection import detect
        from .recovery_vision.points import candidates
        import numpy as np

        a = detect(parent)
        first = a["first"]
        touch = first.get("touch")
        if touch is None or first["kind"] not in ("empty_grasp", "over_grasp", "under_grasp"):
            raise ValueError("未验证的抓取异常，保留复核")
        safe = candidates(parent, a)
        keys = [k for k in sorted(safe) if k <= touch - 8 and not safe[k]["held"]]
        if len(keys) < 2:
            raise ValueError("无两个接触前安全点")
        near = keys[-1]
        far = min(
            keys[:-1],
            key=lambda k: abs(k - (near - 50 if near - 50 >= keys[0] else (near + keys[0]) // 2)),
        )
        with np.load(parent / "steps.npz") as d:

            def point(k, side):
                return dict(
                    step=k,
                    side=side,
                    **safe[k],
                    chunk=int(d["chunk"][k]),
                    chunk_start=int(d["chunk_start"][k]),
                    reason="mechanical_pre_contact_only",
                    columns=d["columns"][k].tolist(),
                )

            return dict(
                near=point(near, "near"),
                far=point(far, "far"),
                approved=False,
                first_error_step=None,
                suspected_contact=touch,
                failure_phase="pick",
                review_only=True,
            )
    if stage in ("near", "far"):
        from .recovery_sim.takeover import recover

        rec = recover(parent, job / "branch", request["point"])
        if not rec.get("export"):
            raise ValueError("专家不合格，见分支回执")
        return rec
    if stage.startswith("export_"):
        from .recovery_sim.verification import audit
        from .recovery_data import export

        branch = Path(request["branch"])
        evidence = audit(parent, branch)
        write(job / "audit.json", evidence)
        if not evidence["ok"]:
            raise ValueError("物理复核未通过")
        movie(branch, job / "expert.mp4", read(branch / "receipt.json")["cut"])
        return export(branch, job / "dataset")
    raise ValueError(node)


if __name__ == "__main__":
    job = Path(sys.argv[1])
    launch = read(job / "launch.json")
    if not __debug__ or launch["supervisor"] != os.getppid() or os.getenv("A3_RECOVERY") != "1":
        raise PermissionError("需要运行中的受信管理任务")
    write(
        job / "started.json",
        dict(
            pid=os.getpid(),
            time=now_text(),
            argv=sys.argv,
            boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            ticks=Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19],
        ),
    )
    try:
        write(job / "result.json", execute(job))
    except Exception:
        write(job / "failure.json", dict(trace=traceback.format_exc(), time=now_text()))
        raise
