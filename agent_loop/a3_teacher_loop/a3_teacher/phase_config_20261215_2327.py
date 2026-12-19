"""训练合同和角色共用的六阶段配置。"""
import math

DEFAULT = dict(normal=1, pick=3, lift=2, transport=2, place=3, retreat=1)
WINDOW = 32


def phase_weights(value=None):
    if value is None:
        return DEFAULT.copy()
    if not isinstance(value, dict) or value.keys() != DEFAULT.keys():
        raise ValueError('phase_weights 需要完整六项 ' + ', '.join(DEFAULT))
    for v in value.values():
        if type(v) not in (int, float) or not 0 < v <= 1.7976931348623157e308 or not math.isfinite(v):
            raise ValueError('阶段权重必须为有限正数')
    return {k: value[k] for k in DEFAULT}
