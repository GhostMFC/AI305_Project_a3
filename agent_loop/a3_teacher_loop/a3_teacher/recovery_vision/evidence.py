"""单案只读投影：没有模型可调用的文件、环境或控制工具。"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

from .points import require

CAMERAS = ("front", "left_wrist", "right_wrist")
PHASES = ("pick", "lift", "transport", "place", "retreat")
QUESTION = """你是 A3 局部视觉诊断教师，只根据本案画面、动作前本体和实际动作独立判断。目标是分批每次五块完整放入目标盒，不能丢失已放入物。首批五块可为正常中间态，遮挡请报证据不足。每一行图依次为同步正面、左腕、右腕，帧 k 在动作 k 前，动作后果要在后续帧确认，左夹爪索引7。不要把推测当成看到的事实。仅返回一个 JSON 对象，不加代码围栏。不确定返回 {"assessment":"insufficient_evidence","gaps":"缺少什么"}。若能定位，按以下格式返回，所有步号均为实际提供的整数，近点不晚于首错动作，抓取选接触前、放置选稳定搬运时。error_interval 是最早错误动作的短连续区间，首错动作严格早于首次可见异常；consequence_step 是首次可见异常当时或之后的结果。陈述正面和左腕各自所见、动作依据及可核验原因，不编造物理数据。
{"assessment":"suspected_anomaly","error_interval":[首错,尾步],"first_visible_step":首次可见,"consequence_step":后果帧,"failure_phase":"pick/lift/transport/place/retreat/unknown 中的一个","front":"正面所见","left_wrist":"左腕所见","action_evidence":"动作依据","reason":"原因","consequence":"结果","gaps":"缺口或无","confidence":0到1的数,"near_step":建议近点,"near_reason":"近点依据"}"""


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Projection:
    def __init__(self, parent, anomaly):
        import numpy as np

        meta = read(parent / "meta.json")
        require(
            anomaly["status"] == "anomaly"
            and anomaly["first"]
            and all(meta[k] == anomaly[k] for k in ("task", "seed", "steps")),
            "非已绑定异常案",
        )
        self.binding = {k: meta[k] for k in ("model", "profile", "task", "seed", "steps")}
        self.binding["archive"] = str(parent.resolve())
        self.n = n = meta["steps"]
        self.first = anomaly["first"]
        with np.load(parent / "steps.npz", allow_pickle=False) as data:
            self.action, self.state, self.blocks, self.starts = (
                data[k] for k in ("action", "state", "chunk", "chunk_start")
            )
        for x in (self.action, self.state):
            require(x.shape == (n, 16) and np.isfinite(x).all(), "本体或动作缺失")
        for x in (self.blocks, self.starts):
            require(x.shape == (n,) and x.dtype.kind in "iu", "缺少真实预测块")
        require(
            np.array_equal(self.starts, np.arange(n) // 50 * 50)
            and np.array_equal(self.blocks, np.arange(n) // 50),
            "预测块记录与执行50步不符",
        )
        self.rgb = [np.load(parent / (c + ".npy"), mmap_mode="r", allow_pickle=False) for c in CAMERAS]
        require(all(x.shape == (n, 256, 256, 3) and x.dtype == np.uint8 for x in self.rgb), "相机不齐")

    def frames(self, previous):
        c = self.first["c"]
        r = self.first["r"] if self.first["r"] is not None else self.n - 1
        anchors = {
            c - 50,
            c - 25,
            c - 12,
            c - 5,
            c,
            c + 6,
            c + 18,
            (c + r) // 2,
            r - 35,
            r - 14,
            r - 4,
            r,
            r + 5,
            r + 20,
            min(self.first["end"], self.n - 1),
        }
        if previous is not None:
            focus = previous.get("focus_step")
            require(
                previous.get("assessment") != "insufficient_evidence"
                and type(focus) is int
                and max(0, c - 50) <= focus <= min(r + 20, self.n - 1),
                "粗看未给出本轮合法细看中心",
            )
            anchors.update(range(focus - 5, focus + 6))
            anchors.update([focus - 15, focus - 10, focus + 15])
        return sorted(t for t in anchors if 0 <= t < self.n)

    def packet(self, previous, coarse):
        from PIL import Image
        import numpy as np

        steps = self.frames(previous)
        rows = []
        # 只取真实图像及对应动作；细看窗口额外含逐步连续的动作。
        for t in steps:
            row = [x[t] for x in self.rgb]
            require(all(x.std() > 1 for x in row), "空白帧")
            rows.append(np.concatenate(row, axis=1))
        pages = []
        for i in range(0, len(rows), 4):
            buf = io.BytesIO()
            Image.fromarray(np.concatenate(rows[i : i + 4], axis=0)).save(buf, format="PNG")
            pages.append(
                dict(steps=steps[i : i + 4], png=base64.b64encode(buf.getvalue()).decode("ascii"))
            )
        question = QUESTION
        if coarse:
            question = (
                QUESTION.split("若能定位")[0]
                + '\n本轮为粗看，不必给最终诊断。仅输出 {"focus_step":最需逐帧复核的首错动作整数步号,"reason":"所见及需核实的问题"}，可选两图之间的步号；无法定位则报告证据不足。'
            )
        elif previous:
            question += (
                "\n本轮为细看。根据加密帧独立给出最终诊断，error_interval 内每步均须有实际动作记录。"
            )
        return dict(
            question=question,
            pages=pages,
            rows=[
                dict(step=t, state=self.state[t].tolist(), action=self.action[t].tolist()) for t in steps
            ],
        )


def check(answer, packet):
    require(answer.get("assessment") == "suspected_anomaly", "未确认视觉异常")
    steps = {row["step"] for row in packet["rows"]}
    start, end = answer["error_interval"]
    visible, consequence, near = (
        answer[k] for k in ("first_visible_step", "consequence_step", "near_step")
    )
    require(
        all(type(t) is int and t in steps for t in (start, end, visible, consequence, near))
        and near <= start <= end
        and start < visible <= consequence
        and set(range(start, end + 1)) <= steps,
        "未投递的证据步或错误时序",
    )
    require(answer["failure_phase"] in PHASES, "失败阶段不明")
    for key in (
        "front",
        "left_wrist",
        "action_evidence",
        "reason",
        "consequence",
        "gaps",
        "near_reason",
    ):
        require(isinstance(answer[key], str) and answer[key].strip(), "缺视觉或动作依据：" + key)
    score = answer["confidence"]
    require(type(score) in (float, int) and 0 < score <= 1, "无有效置信度")
