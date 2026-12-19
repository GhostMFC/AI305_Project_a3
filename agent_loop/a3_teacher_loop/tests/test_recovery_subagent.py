"""Contract tests for the truthful, injected recovery subagent boundary."""
import io
import json
import unittest

from a3_teacher.recovery_subagent import (
    PROTOCOL,
    Request,
    SubagentProtocolError,
    SubagentUnavailable,
    invoke,
    serve,
)


class RecoverySubagent(unittest.TestCase):
    def request(self):
        return Request("req-1", "classify", {"case_id": "c1", "steps": [1, 2]}, "recovery-diagnosis", 1)

    def test_default_is_truthful_unavailable(self):
        with self.assertRaises(SubagentUnavailable):
            invoke(self.request())

    def test_injected_runner_is_called_once_and_bound_to_request(self):
        seen = []

        def runner(request):
            seen.append(request)
            return {"status": "ok", "result": {"assessment": "suspected_anomaly"}}

        result = invoke(self.request(), runner)
        self.assertEqual(result["protocol"], PROTOCOL)
        self.assertEqual(result["request_id"], "req-1")
        self.assertEqual(result["result"]["assessment"], "suspected_anomaly")
        self.assertEqual(seen, [self.request()])

    def test_jsonl_entrypoint_returns_unavailable_without_runner(self):
        request = self.request().as_dict()
        stdin = io.StringIO(json.dumps(request) + "\n")
        stdout = io.StringIO()
        serve(stdin, stdout)
        response = json.loads(stdout.getvalue())
        self.assertEqual(response["status"], "unavailable")
        self.assertEqual(response["request_id"], "req-1")
        self.assertIn("no programmatic", response["reason"])

    def test_jsonl_entrypoint_accepts_injected_runner(self):
        stdout = io.StringIO()
        serve(
            io.StringIO(json.dumps(self.request().as_dict()) + "\n"),
            stdout,
            lambda request: {"status": "ok", "value": request.payload["case_id"]},
        )
        self.assertEqual(json.loads(stdout.getvalue()), {
            "protocol": PROTOCOL, "request_id": "req-1", "status": "ok", "value": "c1"
        })

    def test_protocol_rejects_unknown_fields_and_bad_budget(self):
        raw = self.request().as_dict()
        raw["extra"] = True
        with self.assertRaises(SubagentProtocolError):
            invoke(raw)
        raw = self.request().as_dict()
        raw["budget"] = 0
        with self.assertRaises(SubagentProtocolError):
            invoke(raw)

    def test_runner_response_is_validated(self):
        with self.assertRaises(SubagentProtocolError):
            invoke(self.request(), lambda request: {"status": "ok", "request_id": "other"})
        with self.assertRaises(SubagentProtocolError):
            invoke(self.request(), lambda request: {"result": 1})


if __name__ == "__main__":
    unittest.main()
