"""Local newline-delimited MCP adapter; A3 state and operations belong to Service."""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import stat
import sys
from typing import Any, BinaryIO, Callable

from .phase_config_20261215_2327 import phase_weights

LEGACY_VERSIONS = ('2025-11-25', '2025-06-18', '2025-03-26', '2024-11-05')
MAX_REQUEST = 128 * 1024
MAX_IMAGE_BYTES = 4 * 1024 * 1024
PNG_MAGIC = b'\x89PNG\r\n\x1a\n'


def schema(properties: dict[str, Any], *required: str) -> dict[str, Any]:
    return {'type': 'object', 'properties': properties, 'required': list(required), 'additionalProperties': False}


_weights = phase_weights(None)
TRAINING_ADJUSTMENTS = dict(schema({
    'phase_weights': schema({k: {'type': 'number', 'exclusiveMinimum': 0, 'default': v}
                             for k, v in _weights.items()}, *_weights),
    'replay_ratio': {'type': 'number', 'enum': [0, .5, .65, .8, .9]},
}), minProperties=1)

RUN = {'type': 'string', 'minLength': 1, 'description': 'Existing A3 run handle.'}
ACTION = {'type': 'string', 'minLength': 1, 'description': 'Caller-assigned action ID; reuse for an identical retry.'}
STEP = {'type': 'integer', 'minimum': 0, 'maximum': 12000, 'description': 'Action-pre observation step (zero-based).'}
ARCHIVE = {'type': 'string', 'minLength': 1,
           'description': 'Diagnostic archive id relative to the configured --archive-root.'}
LONG_STEP = {'type': 'integer', 'minimum': 0, 'description': 'Action-pre step (zero-based).'}
CAMERA = {'type': 'string', 'enum': ['front', 'left_wrist', 'right_wrist']}
TOOL_SPECS = {
    'doctor': ('Report adapter and A3 backend readiness without creating an episode.', schema({})),
    'session_open': ('Explicitly create a local A3 run.', schema({
        'seed': {'type': 'integer', 'minimum': 0, 'maximum': 4294967295, 'default': 13000},
        'max_steps': {'type': 'integer', 'minimum': 1, 'maximum': 12000, 'default': 32},
    })),
    'session_status': ('Read current run status without advancing simulation.', schema({'run_id': RUN}, 'run_id')),
    'session_resume': ('Rebuild a local run to its last confirmed control step; never retry a pending action.',
                       schema({'run_id': RUN}, 'run_id')),
    'observe': ('Return current step and RGB camera images without advancing simulation.', schema({'run_id': RUN}, 'run_id')),
    'inspect': ('Read archived RGB at a specified action-pre step without advancing simulation.',
                schema({'run_id': RUN, 'step': STEP}, 'run_id', 'step')),
    'read_trace': ('Read a bounded page of the visible action trace.', schema({
        'run_id': RUN, 'start': {'type': 'integer', 'minimum': 0, 'default': 0},
        'limit': {'type': 'integer', 'minimum': 1, 'maximum': 20, 'default': 10},
    }, 'run_id')),
    'act_submit': ('Execute one bounded left-arm joint delta or one gripper command, not both. '
                   'Supply the expected current step. On timeout query action_status before any retry.', schema({
        'run_id': RUN, 'action_id': ACTION, 'expected_step': STEP,
        'steps': {'type': 'integer', 'minimum': 1, 'maximum': 4, 'default': 1},
        'joint': {'type': 'integer', 'minimum': 0, 'maximum': 6},
        'delta_rad': {'type': 'number', 'minimum': -0.03, 'maximum': 0.03,
                      'description': 'Nonzero left-arm delta in radians.'},
        'gripper': {'type': 'string', 'enum': ['open', 'close']},
    }, 'run_id', 'action_id', 'expected_step')),
    'action_status': ('Read the recorded disposition of an action; does not execute or retry it.',
                      schema({'run_id': RUN, 'action_id': ACTION}, 'run_id', 'action_id')),
    'branch_create': ('Create a separate branch from an archived action-pre step.',
                      schema({'run_id': RUN, 'step': STEP}, 'run_id', 'step')),
    'branch_verify': ('Read the local branch verification result; does not advance simulation.',
                      schema({'run_id': RUN}, 'run_id')),
    'archive_list': ('List long diagnostic archives under the configured archive root.',
                     schema({})),
    'archive_summary': ('Summarize a long diagnostic archive without decoding video.',
                        schema({'archive': ARCHIVE}, 'archive')),
    'archive_view': ('Decode up to 12 evenly spaced frames from one camera in a step range. '
                     'Frame k is the action-pre image of step k.',
                     schema({'archive': ARCHIVE, 'start': LONG_STEP, 'stop': LONG_STEP,
                             'camera': CAMERA, 'max_frames': {'type': 'integer', 'minimum': 1, 'maximum': 12},
                             'stride': {'type': 'integer', 'minimum': 1}},
                            'archive')),
    'archive_zoom': ('Crop and enlarge one frame; the box uses normalized 0-1 image coordinates.',
                     schema({'archive': ARCHIVE, 'step': LONG_STEP, 'camera': CAMERA,
                             'x0': {'type': 'number'}, 'y0': {'type': 'number'},
                             'x1': {'type': 'number'}, 'y1': {'type': 'number'},
                             'scale': {'type': 'integer', 'minimum': 1, 'maximum': 8}},
                            'archive', 'step')),
    'archive_actions': ('Read a bounded page of visible actions from a long diagnostic archive.',
                        schema({'archive': ARCHIVE, 'start': LONG_STEP,
                                'limit': {'type': 'integer', 'minimum': 1, 'maximum': 20}},
                               'archive')),
    'diagnosis_check': ('Validate a long-horizon diagnosis JSON against an archive: evidence steps, '
                        'first visible step, action window and branch step.',
                        schema({'archive': ARCHIVE, 'proposal': {'type': 'string', 'minLength': 2},
                                'viewed_steps': {'type': 'array', 'items': {'type': 'integer'}}},
                               'archive', 'proposal')),
}
PAIR = {'type': 'string', 'minLength': 1}
TRACK = {'type': 'string', 'enum': ['A', 'B']}
for _operation in ('publish_memory_status', 'merge_memory_proposal'):
    _fields = {'session_id': RUN, 'seq': {'type': 'integer', 'minimum': 1},
               'node_id': RUN, 'contract_id': RUN}
    if _operation == 'merge_memory_proposal':
        _fields['proposal_id'] = RUN
    TOOL_SPECS[_operation] = ('Maintain only host-authorized versioned memory.', schema(_fields, *_fields))
for _operation in ('authorize_diagnosis', 'authorize_teleop'):
    TOOL_SPECS[_operation] = ('Authorize this case only after current evidence and stage budget checks.', schema({
        'session_id': RUN, 'seq': {'type': 'integer', 'minimum': 1}, 'node_id': RUN,
        'contract_id': RUN, 'case_id': RUN, 'authorization_id': RUN, 'decision_id': RUN},
        'session_id', 'seq', 'node_id', 'contract_id', 'case_id', 'authorization_id', 'decision_id'))
TOOL_SPECS.update({
    'authorize_recovery': ('Authorize only a host-frozen recovery target after evidence checks.', schema({
        'session_id': RUN, 'seq': {'type': 'integer', 'minimum': 1}, 'node_id': RUN,
        'contract_id': RUN, 'decision_id': RUN, 'target_id': RUN,
        'action': {'type': 'string', 'enum': ['rollback', 'confirmation_callback']}},
        'session_id', 'seq', 'node_id', 'contract_id', 'decision_id', 'target_id', 'action')),
    'status': ('Read ledger status before each manager decision.', schema({})),
    'submit': ('Submit only host-authorized training with the latest status identity.', schema({
        'session_id': RUN, 'seq': {'type': 'integer', 'minimum': 1},
        'node_id': RUN, 'contract_id': RUN, 'decision_id': RUN},
        'session_id', 'seq', 'node_id', 'contract_id')),
    'decide': ('Only continue may propose training_overrides for a new contract. Current training stays frozen.', schema({
        'training_overrides': TRAINING_ADJUSTMENTS,
        'session_id': RUN, 'seq': {'type': 'integer', 'minimum': 1},
        'node_id': RUN, 'contract_id': RUN, 'decision_id': RUN,
        'action': RUN}, 'session_id', 'seq', 'node_id', 'contract_id', 'decision_id', 'action')),
    'read_file': ('Read one host-authorized evidence or memory file.', schema({'path': RUN}, 'path')),
    'write_proposal': ('Write case advice only. Optional training_suggestion has no decision authority.',
                       schema({'name': RUN, 'text': RUN, 'training_suggestion': TRAINING_ADJUSTMENTS},
                              'name', 'text')),
})
for _name in ('select_track', 'observe', 'act_submit', 'action_status', 'resume'):
    _properties = {'pair_id': PAIR, 'track': TRACK}
    _required = ['pair_id', 'track']
    if _name in ('act_submit', 'action_status'):
        _properties['action_id'] = ACTION
        _required.append('action_id')
    if _name == 'act_submit':
        _properties.update({key: value for key, value in TOOL_SPECS['act_submit'][1]['properties'].items()
                            if key not in ('run_id', 'action_id')})
        _properties.update(translation_mm={'type': 'array', 'items': {'type': 'number'},
                                          'minItems': 3, 'maxItems': 3},
                           hold={'type': 'boolean'})
        _required.append('expected_step')
    TOOL_SPECS['teleop_' + _name] = (
        'Operate only a host-authorized correction pair; query action status before retrying.',
        schema(_properties, *_required))
# Preview admits session_open to obtain a fresh observation. It is not a filesystem read-only mode.
PREVIEW_TOOLS = frozenset({'doctor', 'session_open', 'session_status', 'observe', 'inspect', 'read_trace',
                            'action_status', 'archive_list', 'archive_summary', 'archive_view',
                            'archive_zoom', 'archive_actions', 'diagnosis_check', 'status', 'read_file',
                            'teleop_observe', 'teleop_action_status'})
ERRORS = {-32700: 'Parse error', -32600: 'Invalid Request', -32601: 'Method not found',
          -32602: 'Invalid params', -32603: 'Internal error', -32002: 'MCP session not initialized'}


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(',', ':'), allow_nan=False)


def validate(name: str, arguments: dict[str, Any]) -> None:
    spec = TOOL_SPECS[name][1]
    properties = spec['properties']
    unknown = sorted(arguments.keys() - properties.keys())
    missing = sorted(set(spec['required']) - arguments.keys())
    if unknown or missing:
        raise ValueError(f'Invalid fields: missing={missing}, unknown={unknown}')
    for key, value in arguments.items():
        rule = properties[key]
        kind = rule['type']
        if rule is TRAINING_ADJUSTMENTS:
            from .course_decision import training_adjustments
            training_adjustments(value)
            if name == 'decide' and arguments['action'] != 'continue':
                raise ValueError('Only continue may include training_overrides')
            continue
        valid = ((kind == 'integer' and type(value) is int)
                 or (kind == 'number' and (type(value) is int or (type(value) is float and math.isfinite(value))))
                 or (kind == 'boolean' and type(value) is bool)
                 or (kind == 'string' and isinstance(value, str) and bool(value.strip()))
                 or (kind == 'array' and isinstance(value, list)
                      and all((type(item) is int if rule.get('items', {}).get('type') == 'integer'
                               else type(item) in (int, float) and math.isfinite(item)) for item in value)
                      and len(value) >= rule.get('minItems', 0)
                      and len(value) <= rule.get('maxItems', len(value))))
        out_of_range = (valid and kind in ('integer', 'number') and (
            ('minimum' in rule and value < rule['minimum'])
            or ('maximum' in rule and value > rule['maximum'])))
        if (not valid or out_of_range
                or ('enum' in rule and value not in rule['enum'])):
            raise ValueError(f'Invalid {key}.')
    if name == 'act_submit':
        joint_fields = {'joint', 'delta_rad'} & arguments.keys()
        if ('gripper' in arguments and joint_fields) or ('gripper' not in arguments and len(joint_fields) != 2):
            raise ValueError('Specify joint and delta_rad together, or gripper alone.')
        if arguments.get('delta_rad') == 0:
            raise ValueError('Invalid delta_rad: cannot be zero.')


class Adapter:
    def __init__(self, factory: Callable[[], Any], image_root: Path, *, preview_only: bool = False,
                 archive_root: Path | None = None, role_access=None, cases=None,
                 teleop_service=None, handlers=None, status_provider=None):
        self.factory = factory
        self.service: Any = None
        self.image_root = image_root.resolve()
        self.archive_root = archive_root
        self.archive: Any = None
        self.role_access = role_access
        self.cases = cases
        self.teleop_service = teleop_service
        self.handlers = handlers or {}
        self.status_provider = status_provider
        self.names = tuple(name for name in TOOL_SPECS if not preview_only or name in PREVIEW_TOOLS)
        self.names = tuple(name for name in self.names
                           if name not in ('status', 'decide', 'submit', 'read_file', 'write_proposal',
                                           'authorize_diagnosis', 'authorize_teleop', 'authorize_recovery',
                                           'publish_memory_status', 'merge_memory_proposal')
                           or (role_access is not None and name in self.handlers))
        if teleop_service is None or role_access is None:
            self.names = tuple(name for name in self.names if not name.startswith('teleop_'))
        if role_access is not None:
            allowed = role_access.tools_for_role()
            self.names = tuple(name for name in self.names if name in allowed)
        self.negotiated = False
        self.initialized = False

    def close(self) -> None:
        if self.service is not None:
            self.service.close()
        if self.teleop_service is not None:
            self.teleop_service.close()

    def _is_archive_tool(self, name: str) -> bool:
        return name.startswith('archive_') or name == 'diagnosis_check'

    def _archive_service(self) -> Any:
        if self.archive is None:
            from .archive_service import ArchiveService
            self.archive = ArchiveService(self.archive_root, self.image_root / 'archive_cache',
                                          cases=self.cases, defer_delivery=True)
        return self.archive

    def _live_service(self) -> Any:
        if self.service is None:
            self.service = self.factory()
        return self.service

    def error(self, ident: Any, code: int, detail: str | None = None) -> dict[str, Any]:
        error = {'code': code, 'message': ERRORS[code]}
        if detail is not None:
            error['data'] = detail
        return {'jsonrpc': '2.0', 'id': ident, 'error': error}

    def handle(self, request: Any) -> dict[str, Any] | None:
        if not isinstance(request, dict) or request.get('jsonrpc') != '2.0' or not isinstance(request.get('method'), str):
            return self.error(None, -32600)
        method = request['method']
        params = request.get('params', {})
        if 'id' not in request:
            if method == 'notifications/initialized' and self.negotiated and isinstance(params, dict):
                self.initialized = True
            return None
        ident = request['id']
        if type(ident) not in (str, int):
            return self.error(None, -32600)
        if not isinstance(params, dict):
            return self.error(ident, -32602)
        if method == 'initialize':
            version = params.get('protocolVersion')
            if self.negotiated or not isinstance(version, str) or not isinstance(params.get('clientInfo'), dict) or not isinstance(params.get('capabilities'), dict):
                return self.error(ident, -32602)
            self.negotiated = True
            result = {'protocolVersion': version if version in LEGACY_VERSIONS else LEGACY_VERSIONS[0],
                      'serverInfo': {'name': 'a3-teacher-local', 'version': '0.1.0'}, 'capabilities': {'tools': {}}}
        elif method == 'ping':
            result = {}
        elif method not in ('tools/list', 'tools/call'):
            # server/discover intentionally falls back to the legacy handshake in the installed SDK.
            return self.error(ident, -32601)
        elif not self.initialized:
            return self.error(ident, -32002)
        elif method == 'tools/list':
            if 'cursor' in params:
                return self.error(ident, -32602, 'This tool list has no continuation cursor.')
            result = {'tools': [{'name': name, 'description': TOOL_SPECS[name][0],
                                'inputSchema': TOOL_SPECS[name][1]} for name in self.names]}
        else:
            name = params.get('name')
            arguments = params.get('arguments', {})
            if not isinstance(name, str) or not isinstance(arguments, dict):
                return self.error(ident, -32602)
            result = self.call_tool(name, arguments)
        return {'jsonrpc': '2.0', 'id': ident, 'result': result}

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        is_error = False
        try:
            if name not in self.names:
                raise ValueError('Tool is not exposed by this adapter.')
            validate(name, arguments)
            if self.role_access is not None:
                self.role_access.authorize_tool(name, arguments)
            if name in self.handlers:
                # manager 宿主在账本锁内消费身份；这里不可提前消费两次。
                result = (self.handlers[name](**arguments) if self.role_access.role == 'manager'
                          else self.role_access.dispatch(name, arguments, self.handlers,
                                                         status_provider=self.status_provider))
                payload, images = result if isinstance(result, tuple) else (result, [])
            elif name.startswith('teleop_'):
                payload, images = self.teleop_service.call(name, arguments)
            else:
                service = (self._archive_service() if self._is_archive_tool(name)
                           else self._live_service())
                payload, images = service.call(name, arguments)
            content = [{'type': 'text', 'text': compact(payload)}]
            for image in images:
                content.append(self.image_content(Path(image)))
            if self._is_archive_tool(name):
                # 图片编码全部成功后，才登记本会话已返回的证据。
                service.confirm_delivery(payload)
        except (ValueError, RuntimeError, PermissionError) as exc:
            is_error = True
            content = [{'type': 'text', 'text': str(exc)[:1000] or type(exc).__name__}]
        except Exception as exc:
            print(f'A3 MCP tool {name} failed: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
            is_error = True
            content = [{'type': 'text', 'text': 'Tool or image delivery failed. For an action, query action_status before retrying.'}]
        return {'content': content, 'isError': is_error}

    def image_content(self, image: Path) -> dict[str, str]:
        # The server, not the caller, chooses image paths. Never open arbitrary output-adjacent files.
        path = image.resolve(strict=True)
        if not path.is_relative_to(self.image_root) or not stat.S_ISREG(path.stat().st_mode):
            raise ValueError('Observation image is not a regular file in the A3 output root.')
        with path.open('rb') as stream:
            data = stream.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES or not data.startswith(PNG_MAGIC):
            raise ValueError('Observation image exceeds the PNG size limit or has an invalid signature.')
        return {'type': 'image', 'mimeType': 'image/png', 'data': base64.b64encode(data).decode('ascii')}


def reject_constant(value: str) -> Any:
    raise ValueError(f'Invalid JSON number {value}')


def serve(adapter: Adapter, source: BinaryIO, sink: BinaryIO) -> None:
    try:
        while line := source.readline(MAX_REQUEST + 1):
            if len(line) > MAX_REQUEST:
                while line and not line.endswith(b'\n'):
                    line = source.readline(MAX_REQUEST + 1)
                result = adapter.error(None, -32700, 'Request exceeds the line size limit.')
            elif not line.strip():
                continue
            else:
                try:
                    message = json.loads(line.decode('utf-8'), parse_constant=reject_constant)
                except (ValueError, RecursionError):
                    result = adapter.error(None, -32700)
                else:
                    result = adapter.handle(message)
            if result is not None:
                sink.write(compact(result).encode('ascii') + b'\n')
                sink.flush()
    finally:
        adapter.close()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--archive-root', type=Path,
                        help='Long diagnostic archives (exam output root); enables archive tools.')
    parser.add_argument('--preview-only', action='store_true', help='Omit actions and branching; session_open still creates local run artifacts.')
    parser.add_argument('--role-config', type=Path, help='Host-owned frozen role/session configuration.')
    args = parser.parse_args(argv)
    source, protocol = sys.stdin.buffer, sys.stdout.buffer
    # Retain protocol output on a private descriptor; even native renderer and backend writes to fd 1 go to stderr.
    with os.fdopen(os.dup(protocol.fileno()), 'wb') as wire:
        os.dup2(sys.stderr.fileno(), protocol.fileno())
        def service() -> Any:
            from .service import Service
            return Service(args.output_root.resolve())

        try:
            if args.role_config:
                from .role_host import Host
                host = Host(json.loads(args.role_config.read_text(encoding='utf-8')))
                if host.output_root.resolve() != args.output_root.resolve():
                    raise ValueError('role output root does not match CLI')
                serve(Adapter(service, host.output_root, preview_only=args.preview_only,
                              archive_root=host.archive_root, role_access=host.access,
                              cases=host.cases, teleop_service=host.teleop,
                              handlers=host.handlers, status_provider=host.status_provider), source, wire)
            else:
                serve(Adapter(service, args.output_root, preview_only=args.preview_only,
                              archive_root=args.archive_root), source, wire)
        except BrokenPipeError:
            pass


if __name__ == '__main__':
    main()
