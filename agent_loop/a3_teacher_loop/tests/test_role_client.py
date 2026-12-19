import base64
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from a3_teacher import role_client as client
from a3_teacher.role_access import RoleAccess


def response(model='gpt-6.3-astra', calls=None, content='{"ok":true}'):
    message = {'role': 'assistant', 'content': content}
    if calls:
        message['tool_calls'] = calls
    return {'id': 'test-call', 'model': model, 'choices': [{'message': message}]}


def call(name='read_file', arguments='{"path":"allowed"}'):
    return {'id': 'tool-1', 'type': 'function', 'function': {'name': name, 'arguments': arguments}}


@pytest.fixture
def harness(tmp_path, monkeypatch):
    access = RoleAccess('teacher', 'session', 'yundou-gpt', 'gpt-6.3-astra',
                        case_id='case', experiment_root=tmp_path)
    receipts, executed = [], []
    host = SimpleNamespace(access=access, record_model_response=receipts.append)

    class Adapter:
        def handle(self, request):
            return {'result': {'tools': [{'name': 'read_file', 'description': 'exact file',
                                         'inputSchema': {'type': 'object'}}]}}

        def call_tool(self, name, arguments):
            executed.append((name, arguments))
            if arguments.get('path') != 'allowed':
                return {'content': [{'type': 'text', 'text': 'denied'}], 'isError': True}
            return {'content': [{'type': 'text', 'text': 'evidence'},
                                {'type': 'image', 'mimeType': 'image/png',
                                 'data': base64.b64encode(b'\x89PNG\r\n\x1a\ntest').decode()}]}

        def close(self):
            pass

    monkeypatch.setattr(client, 'load_route', lambda *a: ('https://example.test/v1', 'secret-test-key'))
    monkeypatch.setattr(client, 'make_adapter', lambda h: Adapter())
    return host, receipts, executed, tmp_path / 'session.json'


def test_fixed_route_tools_and_multimodal(harness):
    host, receipts, executed, path = harness
    requests = []

    def http(url, payload, key, timeout):
        requests.append(deepcopy(payload))
        assert url == 'https://example.test/v1/chat/completions'
        assert key == 'secret-test-key'
        return response(calls=[call()]) if len(requests) == 1 else response()

    assert client.run(host, prompt='inspect', session_path=path, transport=http)['stop'] == 'completed'
    assert all(req['model'] == 'gpt-6.3-astra' for req in requests)
    assert [t['function']['name'] for t in requests[0]['tools']] == ['read_file']
    assert requests[1]['messages'][-1]['content'][1]['type'] == 'image_url'
    assert len(receipts) == 2 and len(executed) == 1
    assert 'secret-test-key' not in path.read_text(encoding='utf-8')


@pytest.mark.parametrize('reply', [response(model='sol'), response(calls=[call('shell')])])
def test_wrong_model_or_unexposed_tool_no_fallback(harness, reply):
    host, receipts, executed, path = harness
    requests = []

    def http(*args):
        requests.append(1)
        return reply

    assert client.run(host, prompt='x', session_path=path, transport=http)['stop'] == 'error'
    assert len(requests) == 1 and executed == []
    if reply['model'] == 'sol':
        assert receipts == []


def test_call_budget_and_denied_tool_content(harness):
    host, _, executed, path = harness
    result = client.run(host, prompt='x', session_path=path, max_calls=1,
                        transport=lambda *a: response(calls=[call(arguments='{"path":"other"}')]))
    assert result['stop'] == 'call_budget'
    saved = json.loads(path.read_text(encoding='utf-8'))
    assert json.loads(saved['messages'][-1]['content'])['isError']
    assert len(executed) == 1


def test_tool_limit_stops_before_extra_action(harness):
    host, _, executed, path = harness
    result = client.run(host, prompt='x', session_path=path, max_tool_calls=1,
                        transport=lambda *a: response(calls=[call(), call()]))
    assert result['stop'] == 'tool_or_time_budget'
    assert len(executed) == 1


def test_time_limit_prevents_late_tools(harness):
    host, _, executed, path = harness
    times = iter([0, 0, 10])
    result = client.run(host, prompt='x', session_path=path, max_seconds=1,
                        clock=lambda: next(times), transport=lambda *a: response(calls=[call()]))
    assert result['stop'] == 'time_budget' and executed == []


def test_secret_in_exception_or_response_never_saved(harness):
    host, receipts, _, path = harness
    result = client.run(host, prompt='x', session_path=path,
                        transport=lambda *a: response(content='secret-test-key'))
    assert result['stop'] == 'error' and not receipts
    assert 'secret-test-key' not in path.read_text(encoding='utf-8')
    path.unlink()

    def failing_http(*args):
        raise RuntimeError('Authorization secret-test-key')

    client.run(host, prompt='x', session_path=path, transport=failing_http)
    assert 'secret-test-key' not in path.read_text(encoding='utf-8')


def test_wrong_role_route_fails_before_http(harness):
    host, _, _, path = harness
    host.access.model = 'gpt-6-astra'
    with pytest.raises(client.ClientError):
        client.run(host, prompt='x', session_path=path, transport=lambda *a: pytest.fail('HTTP'))


def test_route_loader_uses_config_and_environment(tmp_path, monkeypatch):
    profile = tmp_path / 'profile.yml'
    profile.write_text('provider:\n  yundou-gpt:\n    baseURL: https://example.test/v1\n'
                       '    apiKeyEnv: WP6_TEST_KEY\n    models:\n      - id: gpt-6.3-astra\n', encoding='utf-8')
    monkeypatch.setenv('WP6_TEST_KEY', 'private-test-value')
    access = SimpleNamespace(provider='yundou-gpt', model='gpt-6.3-astra')
    assert client.load_route(access, profile) == ('https://example.test/v1', 'private-test-value')
    monkeypatch.delenv('WP6_TEST_KEY')
    with pytest.raises(client.ClientError, match='禁止 fallback'):
        client.load_route(access, profile)


def test_real_adapter_denies_unlisted_file(tmp_path, monkeypatch):
    from a3_teacher.role_host import Host
    host = Host({'access': {'role': 'teacher', 'session_id': 's', 'provider': 'yundou-gpt',
                           'model': 'gpt-6.3-astra', 'case_id': 'c', 'archive': 'a',
                           'experiment_root': str(tmp_path), 'preview_only': True},
                 'archive_root': str(tmp_path / 'archives'), 'output_root': str(tmp_path / 'out'),
                 'cases': {'a': {'case_id': 'c'}}})
    monkeypatch.setattr(client, 'load_route', lambda *a: ('https://example.test/v1', 'test-key'))
    requests = []

    def http(url, payload, key, timeout):
        requests.append(deepcopy(payload))
        reply = response(calls=[call(arguments=json.dumps({'path': str(tmp_path / 'private')}))]) if len(requests) == 1 else response()
        reply['id'] = 'mock-' + str(len(requests))
        return reply

    result = client.run(host, prompt='test', session_path=tmp_path / 'session.json', transport=http)
    assert result['stop'] == 'completed'
    tool = requests[1]['messages'][-1]
    assert tool['role'] == 'tool' and json.loads(tool['content'])['isError'] is True
    assert 'shell' not in {t['function']['name'] for t in requests[0]['tools']}
