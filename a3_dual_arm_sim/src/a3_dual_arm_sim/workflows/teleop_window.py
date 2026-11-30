"""A single GLFW window for keyboard/mouse control and episode capture."""

from __future__ import annotations

import argparse
import signal
import tempfile
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import glfw
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw, ImageFont

from a3_dual_arm_sim.contracts import FRONT_IMAGE, LEFT_WRIST_IMAGE, STATE
from a3_dual_arm_sim.controllers.teleop import MOTION_KEYS
from a3_dual_arm_sim.data.teleop_capture import TeleopCapture
from a3_dual_arm_sim.paths import project_root

WIDTH, HEIGHT = 1088, 714
TILE = 340
FRONT = (20, 130, 20 + TILE, 130 + TILE)
MOTION = {*MOTION_KEYS, "[", "]"}
KEY_MOTION = {ord(key.upper()): key for key in MOTION}
KEY_NUDGE = {
    glfw.KEY_UP: (1, 0, 0),
    glfw.KEY_DOWN: (-1, 0, 0),
    glfw.KEY_LEFT: (0, 1, 0),
    glfw.KEY_RIGHT: (0, -1, 0),
    glfw.KEY_PAGE_UP: (0, 0, 1),
    glfw.KEY_PAGE_DOWN: (0, 0, -1),
}
COMMANDS = {
    glfw.KEY_ENTER: "run",
    glfw.KEY_P: "run",
    glfw.KEY_BACKSPACE: "retry",
    glfw.KEY_N: "new",
    glfw.KEY_F9: "save",
    glfw.KEY_Q: "quit",
    glfw.KEY_ESCAPE: "quit",
    glfw.KEY_1: "left",
    glfw.KEY_2: "right",
    glfw.KEY_3: "both",
    glfw.KEY_MINUS: "slower",
    glfw.KEY_EQUAL: "faster",
    glfw.KEY_T: "fine",
    glfw.KEY_Z: "close",
    glfw.KEY_C: "open",
    glfw.KEY_SPACE: "pause",
}


def contains(rect, point):
    x, y = point
    return rect[0] <= x < rect[2] and rect[1] <= y < rect[3]


class TeleopWindow:
    def __init__(self, window, capture):
        self.window = window
        self.capture = capture
        self.buttons = []
        self.keys: set[str] = set()
        self.nudges: deque[tuple[int, int, int]] = deque()
        self.commands: deque[str] = deque()
        self.mouse_motion = None
        self.drag_anchor = None
        self.fine_mode = False
        self.fine_press = False
        self.exit_pending = False
        self.dirty = True
        self.fonts = {n: ImageFont.load_default(size=n) for n in (14, 16, 18, 20, 28)}
        glfw.set_key_callback(window, self.key_event)
        glfw.set_mouse_button_callback(window, self.mouse_event)
        glfw.set_cursor_pos_callback(window, self.cursor_event)
        glfw.set_window_focus_callback(window, self.focus_event)
        glfw.set_window_close_callback(window, self.close_event)
        glfw.set_framebuffer_size_callback(window, lambda *_: self.invalidate())
        glfw.set_window_refresh_callback(window, lambda *_: self.invalidate())

        # A textured quad avoids the slow glDrawPixels path in WSLg's OpenGL driver.
        glfw.make_context_current(window)
        self.texture = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        for setting in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, setting, GL.GL_LINEAR)
        for setting in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, setting, GL.GL_CLAMP_TO_EDGE)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D, 0, GL.GL_RGB8, WIDTH, HEIGHT, 0, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, None
        )

    def invalidate(self):
        self.dirty = True

    def clear_input(self):
        self.keys.clear()
        self.nudges.clear()
        self.mouse_motion = None
        self.drag_anchor = None
        self.fine_press = False
        self.capture.policy.clear_motion()

    def key_event(self, _window, key, _scan, event, mods):
        if key in KEY_MOTION:
            motion = KEY_MOTION[key]
            if event == glfw.PRESS and self.capture.phase == "active":
                self.keys.add(motion)
                # Preserve a one-step nudge even if WSL finishes drawing after keyup.
                self.capture.policy.handle_key(ord(motion))
                if motion in MOTION_KEYS and mods & glfw.MOD_SHIFT:
                    self.fine_press = True
            elif event == glfw.RELEASE:
                self.keys.discard(motion)
        elif event == glfw.PRESS and key in KEY_NUDGE and self.capture.phase == "active":
            self.nudges.append(KEY_NUDGE[key])
        elif event == glfw.PRESS and key in COMMANDS:
            self.commands.append(COMMANDS[key])
        self.invalidate()

    def pointer(self):
        x, y = glfw.get_cursor_pos(self.window)
        width, height = glfw.get_window_size(self.window)
        return x * WIDTH / max(width, 1), y * HEIGHT / max(height, 1)

    def mouse_event(self, _window, button, event, mods):
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        if event == glfw.RELEASE:
            self.mouse_motion = self.drag_anchor = None
        elif event == glfw.PRESS:
            point = self.pointer()
            for rect, command in self.buttons:
                if contains(rect, point):
                    if command in MOTION and self.capture.phase == "active":
                        self.mouse_motion = (rect, command)
                        self.capture.policy.handle_key(ord(command))
                        if mods & glfw.MOD_SHIFT:
                            self.fine_press = True
                    elif command not in MOTION:
                        self.commands.append(command)
                    break
            else:
                if self.capture.phase == "active" and contains(FRONT, point):
                    self.drag_anchor = point
        self.invalidate()

    def cursor_event(self, *_):
        if self.mouse_motion and not contains(self.mouse_motion[0], self.pointer()):
            self.mouse_motion = None
        self.invalidate()

    def focus_event(self, _window, focused):
        if not focused:
            self.clear_input()
            if self.capture.phase == "active":
                self.commands.append("pause")
        self.invalidate()

    def close_event(self, window):
        glfw.set_window_should_close(window, False)
        self.commands.append("quit")

    def finish(self, reason, *, save):
        self.clear_input()
        if save and self.capture.output is not None:
            self.capture.message = "Saving data and finalizing videos..."
            self.paint()
        self.capture.finish(reason, save=save)

    def dispatch(self, command):
        capture = self.capture
        if command in ("quit", "quit_now"):
            if (
                command == "quit"
                and capture.in_progress
                and capture.steps
                and not self.exit_pending
            ):
                self.clear_input()
                if capture.phase == "active":
                    capture.start_or_pause()
                self.exit_pending = True
                capture.message = "Press Q again to discard this unsaved episode and quit."
            else:
                glfw.set_window_should_close(self.window, True)
            return
        self.exit_pending = False
        if command == "run" or (command == "pause" and capture.phase == "active"):
            self.clear_input()
            capture.start_or_pause()
        elif command in ("new", "retry"):
            self.clear_input()
            capture.next_scene(same_seed=command == "retry")
        elif command in ("left", "right", "both"):
            self.clear_input()
            capture.policy.select(command)
        elif command in ("slower", "faster"):
            capture.policy.set_speed(capture.policy.speed + (0.1 if command == "faster" else -0.1))
        elif command == "fine":
            self.fine_mode = not self.fine_mode
        elif command in ("open", "close") and capture.phase == "active":
            capture.policy.set_gripper_opening(1.0 if command == "open" else -1.0)
        elif (
            command == "save"
            and capture.in_progress
            and capture.steps
            and capture.args.keep_incomplete
        ):
            self.finish("manual_save", save=True)

    def tick(self):
        for motion in MOTION:
            down = motion in self.keys or (self.mouse_motion and motion == self.mouse_motion[1])
            self.capture.policy.set_key_state(motion, bool(down))
        drag = np.zeros(2)
        if self.drag_anchor is not None:
            dx, dy = np.subtract(self.pointer(), self.drag_anchor)
            radius = np.hypot(dx, dy)
            if radius > 7:
                drag = np.array([-dy, -dx]) * min((radius - 7) / 65, 1.0) / radius
        fine = (
            self.fine_mode
            or self.fine_press
            or any(
                glfw.get_key(self.window, key) == glfw.PRESS
                for key in (glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT)
            )
        )
        self.fine_press = False
        nudge = self.nudges.popleft() if self.nudges else None
        reason = self.capture.tick(drag, fine=fine, nudge_xyz=nudge)
        if reason is not None:
            self.finish(
                reason,
                save=reason == "success"
                or (reason == "time_limit" and self.capture.args.keep_incomplete),
            )

    def paint(self):
        capture = self.capture
        canvas = Image.new("RGB", (WIDTH, HEIGHT), "#101820")
        draw = ImageDraw.Draw(canvas)
        self.buttons = []
        pointer = self.pointer()

        def label(x, y, text, size=16, fill="#e6ecf0", *, anchor="lt"):
            draw.text((x, y), text, font=self.fonts[size], fill=fill, anchor=anchor)

        def button(x, y, width, text, command, *, accent=False, enabled=True):
            rect = (x, y, x + width, y + 36)
            if enabled:
                self.buttons.append((rect, command))
            fill = "#245e56" if accent else "#253440"
            if not enabled:
                fill = "#1a252e"
            elif contains(rect, pointer):
                fill = "#356e65" if accent else "#364a59"
            draw.rounded_rectangle(rect, radius=6, fill=fill)
            label(x + width / 2, y + 18, text, 14, "#e6ecf0" if enabled else "#83929d", anchor="mm")

        phases = {
            "ready": "READY",
            "active": "RECORDING" if capture.output is not None else "PRACTICE",
            "paused": "PAUSED",
            "done": "EPISODE ENDED",
        }
        label(20, 16, "A3 Teleop", 28)
        label(195, 23, phases[capture.phase], 18, "#67d6b2")
        label(
            WIDTH - 20,
            22,
            f"{capture.args.task} {capture.args.profile}  /  seed {capture.seed}"
            f"  /  box {capture.score}/{capture.benchmark.required_cookies}"
            f"  /  {capture.steps} frames  /  {capture.num_saved} saved",
            16,
            anchor="rt",
        )
        goal = (
            "Ten upright cookies in each target column."
            if capture.args.task == "2x10"
            else "Ten upright cookies across the target slots."
        )
        label(20, 63, f"{goal} Open the gripper to release.", 16, "#b9c9d5")
        right_label = {
            "preview": "Low right side  /  operator view",
            "original": "Right wrist",
            "low-side": "Low right side  /  captured view",
        }[capture.args.right_view]
        frames = (
            ("Front  /  drag to move across the table", capture.observation[FRONT_IMAGE]),
            ("Left wrist", capture.observation[LEFT_WRIST_IMAGE]),
            (right_label, capture.right_preview),
        )
        for i, (title, rgb) in enumerate(frames):
            x = 20 + i * (TILE + 14)
            label(x, 104, title)
            canvas.paste(
                Image.fromarray(rgb).resize((TILE, TILE), Image.Resampling.BILINEAR), (x, 130)
            )
        if self.drag_anchor is not None:
            x, y = self.drag_anchor
            dx, dy = pointer
            draw.line((x, y, dx, dy), fill="#67d6b2", width=2)
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline="#67d6b2", width=2)

        for x, name, key in ((20, "Left", "1"), (111, "Right", "2"), (202, "Both", "3")):
            button(
                x,
                493,
                83,
                f"{name} [{key}]",
                name.lower(),
                accent=capture.policy.selected == name.lower(),
            )
        button(302, 493, 35, "-", "slower")
        speed = f"{capture.policy.speed:.0%} speed"
        label(388, 510, "1 mm / tick" if self.fine_mode else speed, 16, anchor="mm")
        button(440, 493, 35, "+", "faster")
        button(491, 493, 97, "Fine [T]", "fine", accent=self.fine_mode)
        active = capture.phase == "active"
        button(604, 493, 89, "Close [Z]", "close", enabled=active)
        button(701, 493, 89, "Open [C]", "open", enabled=active)
        left, right = np.clip(capture.observation[STATE][[7, 15]], 0.0, 1.0)
        label(813, 503, f"Opening   L {left:.0%}   R {right:.0%}", 16)
        for i, pair in enumerate(
            (
                (("Back [S]", "s"), ("Forward [W]", "w")),
                (("Left [A]", "a"), ("Right [D]", "d")),
                (("Down [F]", "f"), ("Up [R]", "r")),
                (("Roll - [K]", "k"), ("Roll + [I]", "i")),
                (("Pitch - [L]", "l"), ("Pitch + [J]", "j")),
                (("Yaw - [O]", "o"), ("Yaw + [U]", "u")),
            )
        ):
            for j, (title, command) in enumerate(pair):
                button(20 + i * 176 + j * 86, 543, 82, title, command, enabled=active)

        text = {"ready": "Start [Enter]", "active": "Pause [P]", "paused": "Resume [Enter]"}.get(
            capture.phase, "Start [Enter]"
        )
        button(20, 605, 151, text, "run", accent=True, enabled=capture.phase != "done")
        button(181, 605, 160, "Retry [Backspace]", "retry")
        button(351, 605, 145, "New scene [N]", "new")
        if capture.args.keep_incomplete:
            button(
                506,
                605,
                147,
                "Save episode [F9]",
                "save",
                enabled=capture.in_progress and capture.steps > 0,
            )
        button(WIDTH - 130, 605, 110, "Quit [Q]", "quit")
        label(20, 662, capture.message, 18)
        label(
            20,
            690,
            "Tap arrows or PgUp/PgDn for 1 mm. Hold Shift for fine motion. Use [ or ] to adjust grip.",
            14,
            "#a8bac7",
        )
        if capture.output is not None:
            label(
                WIDTH - 20,
                690,
                "Trial capture" if capture.args.keep_incomplete else "Save on task completion",
                14,
                "#a8bac7",
                anchor="rt",
            )

        glfw.make_context_current(self.window)
        width, height = glfw.get_framebuffer_size(self.window)
        if width and height:
            GL.glViewport(0, 0, width, height)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            GL.glTexSubImage2D(
                GL.GL_TEXTURE_2D,
                0,
                0,
                0,
                WIDTH,
                HEIGHT,
                GL.GL_RGB,
                GL.GL_UNSIGNED_BYTE,
                np.asarray(canvas),
            )
            GL.glEnable(GL.GL_TEXTURE_2D)
            GL.glBegin(GL.GL_TRIANGLE_STRIP)
            for u, v, x, y in ((0, 1, -1, -1), (1, 1, 1, -1), (0, 0, -1, 1), (1, 0, 1, 1)):
                GL.glTexCoord2f(u, v)
                GL.glVertex2f(x, y)
            GL.glEnd()
            GL.glDisable(GL.GL_TEXTURE_2D)
            glfw.swap_buffers(self.window)
        self.dirty = False

    def run(self):
        deadline = time.perf_counter()
        while not glfw.window_should_close(self.window):
            glfw.poll_events()
            while self.commands:
                self.dispatch(self.commands.popleft())
                self.invalidate()
                if glfw.window_should_close(self.window):
                    return
            now = time.perf_counter()
            if self.capture.phase == "active" and now >= deadline:
                self.tick()
                deadline = now + 1 / self.capture.fps
                self.invalidate()
            if self.dirty:
                self.paint()
            if self.capture.phase == "active":
                wait = min(max(deadline - time.perf_counter(), 0), 0.05)
                if wait > 0:
                    glfw.wait_events_timeout(wait)
            else:
                glfw.wait_events_timeout(0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("2x5", "2x10"), default="2x10")
    parser.add_argument("--profile", choices=("basic", "medium", "advanced"), default="basic")
    parser.add_argument("--seed", type=int, help="Fixed first scene. New scenes use random seeds.")
    parser.add_argument(
        "--right-view", choices=("preview", "original", "low-side"), default="preview"
    )
    parser.add_argument(
        "--render-quality",
        choices=("fast", "full"),
        default="fast",
        help="Fast skips dynamic shadows. Full matches the original camera appearance.",
    )
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument(
        "--out-root", type=Path, default=project_root().parent / "results_local" / "teleop"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--practice", action="store_true", help="Operate without creating any files.")
    mode.add_argument(
        "--keep-incomplete", action="store_true", help="Enable manual F9 saves for trial episodes."
    )
    args = parser.parse_args()
    if args.max_steps < 1 or (args.seed is not None and args.seed < 0):
        parser.error("Use a positive step limit and a nonnegative seed.")

    if not glfw.init():
        raise SystemExit(
            "Cannot open a desktop window. Run on Windows or in WSL with WSLg enabled."
        )
    window = None
    try:
        _, _, available_width, available_height = glfw.get_monitor_workarea(
            glfw.get_primary_monitor()
        )
        scale = min(1.0, (available_width - 40) / WIDTH, (available_height - 60) / HEIGHT)
        window = glfw.create_window(
            int(WIDTH * scale), int(HEIGHT * scale), "A3 Teleop", None, None
        )
        if not window:
            raise SystemExit("Failed to open the A3 Teleop window.")
        output = None
        if not args.practice:
            args.out_root.mkdir(parents=True, exist_ok=True)
            mode_name = "trial" if args.keep_incomplete else "demos"
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output = Path(
                tempfile.mkdtemp(
                    dir=args.out_root.resolve(),
                    prefix=f"{args.task}_{args.profile}_{mode_name}_{stamp}_",
                )
            )
        capture = TeleopCapture(args, output)
        try:
            ui = TeleopWindow(window, capture)
            glfw.make_context_current(window)
            glfw.swap_interval(0)
            handler = signal.signal(signal.SIGINT, lambda *_: ui.commands.append("quit_now"))
            try:
                ui.run()
            finally:
                signal.signal(signal.SIGINT, handler)
        finally:
            capture.close()
    finally:
        if window:
            glfw.destroy_window(window)
        glfw.terminate()
