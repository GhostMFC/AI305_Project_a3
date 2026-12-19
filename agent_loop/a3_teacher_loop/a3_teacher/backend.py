"""连接已安装的 A3 课程仿真，不依赖 DSH。"""
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import os


CAMERAS = ('front', 'left_wrist', 'right_wrist')


def doctor():
    import a3_dual_arm_sim
    from a3_dual_arm_sim.paths import resource_root

    root = resource_root()
    source = Path(a3_dual_arm_sim.__file__).resolve().parent
    # 记录本机实际读取的版本线索；新版环境是未跟踪的目录，不借用旧仓库提交。
    groups = [(root, ('configs/*.yaml', 'models/*.xml', 'assets/a3/meshes/*')),
              (source, ('config.py', 'sim/*.py', 'tasks/cookie_transfer.py',
                        'workflows/episode_execution.py', 'workflows/course_protocol.py'))]
    stamps = {}
    for base, patterns in groups:
        for pattern in patterns:
            for path in sorted(base.glob(pattern)):
                if path.is_file():
                    stat = path.stat()
                    stamps[str(path)] = {'updated_utc': datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                                         'bytes': stat.st_size}
    return {'source': str(source), 'assets': str(root), 'render': os.environ.get('MUJOCO_GL', 'default'),
            'versions': {name: version(name) for name in ('a3-dual-arm-sim', 'mujoco', 'numpy', 'gymnasium', 'Pillow')},
            'asset_versions': stamps}


class Course:
    def __init__(self, seed, reset_options=None, render_cameras=True, *, task='2x5',
                 profile='basic', max_steps=None, construction=None):
        from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

        # 沿用课程的环境构造与完整 reset 参数，避免只记录 seed。
        max_steps = max_steps or (12000 if task.startswith('2x10') else 6000)
        construction = dict(construction or {})
        runner = make_cookie_benchmark(task, profile=profile, protocol='course-v1',
                                       max_steps=max_steps, **construction)
        options = {
            'randomize_cookies': runner.randomize_cookies, 'randomize_boxes': runner.randomize_boxes,
            'randomize_source_bin': runner.randomize_boxes, 'randomize_target_bin': runner.randomize_boxes,
            'source_bin_noise_m': runner.source_bin_noise_m, 'target_bin_noise_m': runner.target_bin_noise_m,
            'target_bin_yaw_noise_rad': runner.target_bin_yaw_noise_rad, 'randomization_profile': profile,
            'appearance_seed': seed, 'randomization_settings': runner.randomization_settings,
        }
        if reset_options is not None:
            options = reset_options
        # 重放只核对物理时关掉相机，6000 步能快数倍；正常回合保持三路画面。
        self.env = runner.create_env(render_cameras=render_cameras)
        try:
            self.observation, self.info = self.env.reset(seed=seed, options=options)
            self.ended = False
            self.contract = {'task': task, 'protocol': 'course-v1', 'profile': profile,
                             'max_steps': max_steps, 'construction': construction,
                             'instruction': 'Fill the target box.',
                             'seed': seed, 'reset_options': options, 'action_mode': self.env.action_mode,
                             'config': asdict(runner.config), 'task_config': asdict(self.env.task_config),
                             'physics_timestep_s': self.env.model.opt.timestep,
                             'control_period_s': self.env.model.opt.timestep * self.env.config.substeps,
                             'layout': self.env.randomization_metadata, 'environment': doctor()}
            if self.env.action_mode != 'joint_position':
                raise RuntimeError('当前配置没有使用 joint_position')
        except BaseException:
            self.env.close()
            raise

    def save_frames(self, directory):
        from PIL import Image

        directory.mkdir(parents=True, exist_ok=True)
        for camera in CAMERAS:
            Image.fromarray(self.observation[f'observation.images.{camera}']).save(directory / f'{camera}.png')

    def body(self):
        return self.observation['observation.state'].tolist()

    def command(self):
        # 保持未指定关节的上一次目标，不用受重力影响的实测位置替代。
        return self.env._last_applied_action.copy()

    def step(self, command):
        self.observation, _, terminated, truncated, self.info = self.env.step(command)
        self.ended = terminated or truncated
        return self.info['applied_action']

    def snapshot(self):
        # 裁判快照只落盘，不进入 observe/inspect 的模型投影。
        result = {'qpos': self.env.data.qpos.copy(), 'qvel': self.env.data.qvel.copy(),
                'hold': self.info.get('success_hold_count', self.env._success_hold_count), 'success': bool(self.info.get('success', False)),
                'target_count': self.info.get('cookies_in_target'),
                'target_columns': list(self.info.get('target_column_counts', ())),
                'safety_reason': self.info.get('safety_reason'), 'ended': self.ended}
        # 物体与释放证据仅供程序审计，不投影给控制模型。
        env = self.env
        active = getattr(env, '_active', None)
        ids = [i for i in range(env.task_config.cookie_count) if active is None or active[i]]
        result['cookie_positions'] = env.cookie_positions.copy()
        result['active_cookie_ids'] = ids
        result['released'] = all(not any(env.privileged_left_finger_contacts(i))
                                 and not any(env.privileged_right_finger_contacts(i)) for i in ids)
        result['outside_count'] = sum(not env._cookie_inside_source(i)
                                      and not env._cookie_inside_target(i) for i in ids)
        metrics = self.info.get('scenario_metrics') or {}
        result['outside_count'] = metrics.get('cookies_outside_containers', result['outside_count'])
        result['target_counts'] = metrics.get('target_counts', [self.info.get('cookies_in_target')])
        result['target_quotas'] = self.contract['layout'].get('target_quotas',
                                                          [20 if self.contract['task'].startswith('2x10') else 10])
        result['required_hold'] = env.task_config.success_hold_steps
        return result

    def relative_command(self, translation_mm):
        import numpy as np

        # 只读取本体末端姿态并锁姿，不读取物体坐标或代替教师选择目标。
        pose = np.asarray(self.observation['observation.eef_pose']).reshape(2, 7)[0]
        command = self.command()
        command[:7] = self.env.solve_ik(pose[:3] + np.asarray(translation_mm) / 1000,
                                       pose[3:], command[:7], arm='L')
        return command

    def close(self):
        self.env.close()
