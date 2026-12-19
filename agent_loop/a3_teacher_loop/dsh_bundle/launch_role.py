"""受控 MCP 启动入口；不调用模型，不启动 DSH 全局工具。"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--mode', choices=('check', 'mcp', 'dsh', 'run'), default='check')
    parser.add_argument('--prompt')
    parser.add_argument('--session-output')
    parser.add_argument('--profile')
    parser.add_argument('--max-calls', type=int, default=8)
    parser.add_argument('--max-seconds', type=float, default=120)
    parser.add_argument('--max-tool-calls', type=int, default=32)
    args = parser.parse_args(argv)
    if args.mode == 'dsh':
        parser.error('DSH 原生内建工具隔离尚未证实，拒绝启动；不能以配置布尔值代替验收')
    from a3_teacher.role_host import Host
    host = Host(args.config)
    if args.mode == 'run':
        if not args.prompt or not args.session_output:
            parser.error('run 需要 --prompt 和 --session-output')
        from a3_teacher.role_client import run
        result = run(host, prompt=args.prompt, session_path=args.session_output,
                     max_calls=args.max_calls, max_seconds=args.max_seconds,
                     max_tool_calls=args.max_tool_calls, profile=args.profile)
        print(json.dumps(result, ensure_ascii=False))
        if result['stop'] != 'completed':
            raise SystemExit(1)
        return
    if args.mode == 'check':
        print(json.dumps({'role': host.access.role, 'provider': host.access.provider,
                          'model': host.access.model, 'tools': host.access.tools_for_role(),
                          'preview_only': host.access.preview_only,
                          'model_called': False, 'gpu_started': False}, ensure_ascii=False))
        return
    from a3_teacher.mcp_server import main as serve
    serve(['--role-config', str(Path(args.config).resolve()),
           '--output-root', str(host.output_root)])


if __name__ == '__main__':
    main()
