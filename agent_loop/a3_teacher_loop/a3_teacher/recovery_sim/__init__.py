"""按需导入仿真，避免在选卡前初始化 EGL。"""


def screen_many(parent, steps, done, held):
    from .takeover import screen_many as screen

    return screen(parent, steps, done, held)
