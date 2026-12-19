"""只读复核历史六条，不调用审批、不赋予训练资格。"""

from pathlib import Path
import sys
from .recovery_pool import RUNS, write


def review(dest, mode):
    from .recovery_data import historical_rows, check, mix

    rows = historical_rows(RUNS / "independent/20261218_231241/receipts.json")
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "historical_only.json", rows)
    if mode == "data":
        for row in rows:
            result = check(Path(row["branch_path"]), Path(row["dataset_path"]))
            write(dest / (row["branch_id"] + ".json"), result)
            print(row["branch_id"], result["ok"], flush=True)
        for regression in [False, True]:
            report = mix(rows, dest / ("regression" if regression else "normal"), 640, regression)
            if not report["ok"]:
                raise ValueError(report)
            print(report, flush=True)
    elif mode == "physics":
        from .recovery_sim.detection import detect
        from .recovery_sim.verification import audit

        failures = []
        for folder in sorted({r["parent_episode_id"] for r in rows}):
            parent = Path(folder)
            anomaly = detect(parent)
            write(dest / (parent.name + ".json"), anomaly)
            kind = (anomaly['first'] or {}).get('kind')
            expected = 'over_grasp' if parent.name.endswith('83124100') else 'empty_grasp'
            print(parent.name, anomaly['status'], kind)
            if kind != expected:
                failures.append(parent.name)
        for row in rows:
            result = audit(Path(row["parent_episode_id"]), Path(row["branch_path"]))
            write(dest / (row["branch_id"] + ".json"), result)
            print(row["branch_id"], result["ok"])
            if not result['ok']:
                failures.append(row['branch_id'])
        if failures:
            raise ValueError(failures)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    review(Path(sys.argv[1]), sys.argv[2])
