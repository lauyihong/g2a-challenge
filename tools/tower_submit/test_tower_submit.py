"""Offline regression tests. No website/model/SSH connections; fake responses only."""
import contextlib
import io
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

import tower_submit as app


# Synthetic values only. Never use or save real credentials in tests.
COOKIE = "fixture_session=synthetic_cookie_value"
CSRF = "synthetic_csrf_value"
URL = "wss://example.invalid/policy/act/synthetic_private_suffix"
ENDPOINT = {"endpoint_id": "endpoint-1", "display_name": "Fixture", "url": URL,
            "supported_variants": [app.VARIANT]}
TRACK = {"id": "task32-fixture", "version": "fixture-v1", "access": "public",
         "action_dt_s": 0.1, "variants": [{"id": app.VARIANT, "episodes": 10}]}


def run_item(status="evaluated", **kw):
    return {"submission_id": "run-1", "model_name": "Fixture", "evaluation_status": status,
            "episodes": {"planned": 10, "resolved": 10}, **kw}


class Response:
    def __init__(self, value):
        self.value = json.dumps(value).encode()

    def read(self, limit=None):
        return self.value[:limit]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class FakeOpener:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def open(self, request, timeout=None):
        self.calls.append(request)
        if not self.answers:
            raise AssertionError("Unexpected HTTP call (blocked offline)")
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Response(answer)


class Tests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(app.os.environ, {}, clear=True))
        self.stack.enter_context(patch.object(app.time, "sleep"))
        self.stack.enter_context(patch.object(socket, "create_connection", side_effect=AssertionError("Network forbidden")))
        self.stack.enter_context(patch.object(app, "SAFE", app.Redactor()))
        self.stack.enter_context(patch.object(app, "load_models", self.models))
        self.tmp = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch.object(app, "ACCOUNT", self.tmp / "TOWER_ACCOUNT_PRIVATE.txt"))

    def write_account(self, text="email: fixture@example.invalid\npassword: synthetic_password_value\n"):
        app.ACCOUNT.write_text(text, encoding="utf-8")

    def models(self):
        app.SAFE.url(URL)
        return {"act": {URL}}

    def call(self, argv, answers=(), authenticated=True):
        if authenticated:
            app.os.environ["TOWER_SESSION_COOKIE"] = COOKIE
        fake = FakeOpener(answers)
        output = io.StringIO()
        with patch.object(app.urllib.request, "build_opener", return_value=fake), contextlib.redirect_stdout(output):
            rc = app.main(argv)
        return rc, output.getvalue(), fake.calls

    def me(self):
        return {"team_id": "team-1", "team_name": "Fixture Team", "email": "fixture@example.invalid", "csrf_token": CSRF}

    def queue_answers(self, runs=(), qualification=None):
        return [self.me(), [ENDPOINT], [TRACK], qualification or {"preflight_id": "check-1", "status": "passed"}, {"items": list(runs)}]

    def assert_no_secrets(self, output):
        for secret in (URL, "synthetic_private_suffix", COOKIE, "synthetic_cookie_value", CSRF):
            self.assertNotIn(secret, output)

    def test_offline_all_mutations_no_network(self):
        commands = [["save-endpoint", "--model", "act", "--name", "Fixture"],
                    ["check", "--endpoint", "Fixture", "--wait"],
                    ["queue", "--endpoint", "Fixture", "--precheck"], ["retry", "--run", "run-1"]]
        for argv in commands:
            with self.subTest(command=argv[0]):
                rc, out, calls = self.call(argv, authenticated=False)
                self.assertEqual(rc, 0)
                self.assertIn("DRY-RUN", out)
                self.assertEqual(calls, [])
                self.assert_no_secrets(out)

    def test_execute_requires_session(self):
        rc, out, calls = self.call(["queue", "--endpoint", "Fixture", "--execute"], authenticated=False)
        self.assertEqual(rc, 1)
        self.assertEqual(calls, [])

    def test_account_file_logs_in_then_reads_me(self):
        self.write_account()
        rc, out, calls = self.call(["whoami"], [{}, self.me()], authenticated=False)
        self.assertEqual(rc, 0)
        self.assertEqual([c.get_method() for c in calls], ["POST", "GET"])
        self.assertTrue(calls[0].full_url.endswith("/api/v1/auth/login"))
        self.assertEqual(json.loads(calls[0].data), {"email": "fixture@example.invalid", "password": "synthetic_password_value"})
        self.assertTrue(calls[1].full_url.endswith("/api/v1/me"))
        self.assertIn("Fixture Team", out)
        self.assertNotIn("synthetic_password_value", out)

    def test_account_login_once_for_many_requests(self):
        self.write_account()
        rc, out, calls = self.call(["runs"], [{}, self.me(), {"items": [run_item()]}], authenticated=False)
        self.assertEqual(rc, 0)
        self.assertEqual(sum(c.full_url.endswith("/auth/login") for c in calls), 1)

    def test_env_cookie_wins_over_account_file(self):
        self.write_account()
        rc, out, calls = self.call(["whoami"], [self.me()])
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0].full_url.endswith("/api/v1/me"))

    def test_login_failure_never_echoes_password(self):
        self.write_account()
        error = urllib.error.HTTPError(app.BASE + "/auth/login", 401, "no", {}, io.BytesIO(b'{"error":{"code":"x","message":"synthetic_password_value"}}'))
        rc, out, calls = self.call(["whoami"], [error], authenticated=False)
        self.assertEqual(rc, 1)
        self.assertIn("登录失败", out)
        self.assertEqual(len(calls), 1)
        self.assertNotIn("synthetic_password_value", out)

    def test_malformed_account_file_stops_offline(self):
        self.write_account("email: fixture@example.invalid\n")
        rc, out, calls = self.call(["whoami"], authenticated=False)
        self.assertEqual(rc, 1)
        self.assertEqual(calls, [])

    def test_account_file_enables_authenticated_dry_run(self):
        self.write_account()
        rc, out, calls = self.call(["save-endpoint", "--model", "act", "--name", "New"], [{}, self.me(), [ENDPOINT]], authenticated=False)
        self.assertEqual(rc, 0)
        self.assertIn("DRY-RUN", out)
        self.assertEqual([c.get_method() for c in calls], ["POST", "GET", "GET"])
        self.assert_no_secrets(out)

    def test_endpoint_task_summary_is_one_line(self):
        self.assertEqual(app.task_summary([app.VARIANT]), "Task3-2")
        self.assertEqual(app.task_summary(["task1-2_tower_transfer_2", app.VARIANT]), "Task3-2 (+1 other)")
        self.assertEqual(app.task_summary(["task1-2_tower_transfer_2"]), "no Task3-2 (+1 other)")

    def test_whoami_redacts_csrf(self):
        rc, out, calls = self.call(["whoami"], [self.me()])
        self.assertEqual(rc, 0)
        self.assertIn("team-1", out)
        self.assert_no_secrets(out)

    def test_endpoint_names_do_not_leak_url(self):
        data = {**ENDPOINT, "display_name": "echo " + URL}
        rc, out, _ = self.call(["endpoints"], [self.me(), [data]])
        self.assertEqual(rc, 0)
        self.assert_no_secrets(out)

    def test_authenticated_save_dry_run(self):
        rc, out, calls = self.call(["save-endpoint", "--model", "act", "--name", "Fixture"], [self.me(), []])
        self.assertEqual(rc, 0)
        self.assertIn("/api/v1/teams/team-1/endpoints", out)
        self.assertTrue(all(c.method == "GET" for c in calls))
        self.assert_no_secrets(out)

    def test_mock_save_execute_exact_payload(self):
        rc, out, calls = self.call(["save-endpoint", "--model", "act", "--name", "Fixture", "--execute"],
                                  [self.me(), [], ENDPOINT])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(calls[-1].data), {"display_name": "Fixture", "url": URL, "supported_variants": [app.VARIANT]})
        self.assertEqual(calls[-1].get_header("X-csrf-token"), CSRF)
        self.assert_no_secrets(out)

    def test_queue_dry_run_only_get_and_matching_release(self):
        rc, out, calls = self.call(["queue", "--endpoint", "Fixture"], self.queue_answers())
        self.assertEqual(rc, 0)
        self.assertTrue(all(c.method == "GET" for c in calls))
        self.assertIn("track_id=task32-fixture&track_version=fixture-v1", calls[-2].full_url)
        self.assertIn('"track_version": "fixture-v1"', out)
        self.assert_no_secrets(out)

    def test_queue_at_limit_rejected(self):
        runs = [run_item("running" if i == 0 else "queued", submission_id=f"run-{i}") for i in range(6)]
        rc, out, calls = self.call(["queue", "--endpoint", "Fixture", "--execute"], self.queue_answers(runs))
        self.assertEqual(rc, 1)
        self.assertTrue(all(c.method == "GET" for c in calls))

    def test_queue_needs_passed_and_no_unknown_state(self):
        for status in ("queued", "failed", "unknown"):
            answers = self.queue_answers(qualification={"preflight_id": "check-1", "status": status})
            rc, out, calls = self.call(["queue", "--endpoint", "Fixture", "--execute"], answers)
            self.assertEqual(rc, 1)
            self.assertTrue(all(c.method == "GET" for c in calls))

    def test_queue_mock_execute_idempotency_and_payload(self):
        key = "synthetic_idempotency_value_123456"
        app.os.environ["TOWER_IDEMPOTENCY_KEY"] = key
        rc, out, calls = self.call(["queue", "--endpoint", "Fixture", "--execute"], self.queue_answers() + [run_item("queued")])
        self.assertEqual(rc, 0)
        self.assertEqual(calls[-1].get_header("Idempotency-key"), key)
        self.assertEqual(json.loads(calls[-1].data), {"team_id": "team-1", "endpoint_id": "endpoint-1",
            "track_id": "task32-fixture", "track_version": "fixture-v1", "model_name": "Fixture"})
        self.assertNotIn(key, out)
        self.assert_no_secrets(out)

    def test_no_ambiguous_or_wrong_rate_track(self):
        for tracks in ([TRACK, TRACK], [{**TRACK, "action_dt_s": 1/30}], [{**TRACK, "access": "internal"}]):
            rc, _, calls = self.call(["check", "--endpoint", "Fixture", "--execute"], [self.me(), [ENDPOINT], tracks])
            self.assertEqual(rc, 1)
            self.assertTrue(all(c.method == "GET" for c in calls))

    def test_check_mock_wait_success(self):
        answers = [self.me(), [ENDPOINT], [TRACK], {"preflight_id": "check-1"},
                   {"preflight_id": "check-1", "status": "checking"}, {"preflight_id": "check-1", "status": "passed"}]
        rc, out, calls = self.call(["check", "--endpoint", "Fixture", "--execute", "--wait"], answers)
        self.assertEqual(rc, 0)
        self.assertEqual(sum(c.method == "POST" for c in calls), 1)
        self.assertIn("passed", out)

    def test_check_failure_details_scrubbed(self):
        answers = [self.me(), [ENDPOINT], [TRACK], {"preflight_id": "check-1"},
            {"preflight_id": "check-1", "status": "failed", "variants": [{"failure": {"code": "endpoint_disconnected", "message": URL}}]}]
        rc, out, _ = self.call(["check", "--endpoint", "Fixture", "--execute", "--wait"], answers)
        self.assertEqual(rc, 1)
        self.assertIn("endpoint_disconnected", out)
        self.assert_no_secrets(out)

    def test_check_mismatched_id_stops(self):
        answers = [self.me(), [ENDPOINT], [TRACK], {"preflight_id": "check-1"}, {"preflight_id": "check-2", "status": "passed"}]
        rc, _, _ = self.call(["check", "--endpoint", "Fixture", "--execute", "--wait"], answers)
        self.assertEqual(rc, 1)

    def test_retry_only_failed_and_allowed(self):
        for status, allowed, resolved in [("evaluated", True, 10), ("unfinished", True, 3), ("failed", False, 3), ("failed", True, 10)]:
            item = run_item(status, retry_allowed=allowed, episodes={"planned": 10, "resolved": resolved})
            rc, _, calls = self.call(["retry", "--run", "run-1", "--execute"], [self.me(), {"items": [item]}])
            self.assertEqual(rc, 1)
            self.assertTrue(all(c.method == "GET" for c in calls))

    def test_retry_mock_execute_generation(self):
        item = run_item("failed", retry_allowed=True, retry_generation=3, episodes={"planned": 10, "resolved": 7})
        rc, out, calls = self.call(["retry", "--run", "run-1", "--execute"], [self.me(), {"items": [item]}, run_item("queued")])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(calls[-1].data), {"expected_retry_generation": 3})
        self.assertEqual(calls[-1].full_url, app.BASE + "/submissions/run-1/retry")

    def test_unknown_status_and_pagination_stop(self):
        for payload in ({"items": [run_item("new_status")]}, {"items": [], "has_more": True}, {"items": [], "total": 1}):
            rc, _, _ = self.call(["runs"], [self.me(), payload])
            self.assertEqual(rc, 1)

    def test_watch_stops_at_no_active(self):
        rc, out, calls = self.call(["watch"], [self.me(), {"items": [run_item("queued")]}, {"items": [run_item()]}])
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 3)

    def test_http_401_403_429_never_retry_or_echo(self):
        for status in (401, 403, 429):
            error = urllib.error.HTTPError(app.BASE + "/me", status, "failure", {}, io.BytesIO(URL.encode()))
            rc, out, calls = self.call(["whoami"], [error])
            self.assertEqual(rc, 1)
            self.assertEqual(len(calls), 1)
            self.assert_no_secrets(out)

    def test_error_body_echo_is_redacted(self):
        error = urllib.error.HTTPError(app.BASE + "/submissions", 409, "conflict", {},
            io.BytesIO(json.dumps({"error": {"code": "conflict", "message": URL + " " + CSRF + " " + COOKIE}}).encode()))
        rc, out, calls = self.call(["queue", "--endpoint", "Fixture", "--execute"], self.queue_answers() + [error])
        self.assertEqual(rc, 1)
        self.assertEqual(sum(c.method == "POST" for c in calls), 1)
        self.assert_no_secrets(out)

    def test_queue_rejects_mismatched_qualification(self):
        for key in ("track_id", "track_version", "endpoint_id"):
            q = {"preflight_id": "check-1", "status": "passed", key: "mismatch"}
            rc, _, calls = self.call(["queue", "--endpoint", "Fixture", "--execute"], self.queue_answers(qualification=q))
            self.assertEqual(rc, 1)
            self.assertTrue(all(c.method == "GET" for c in calls))

    def test_result_preserves_counts_and_scrubs(self):
        result = {"submission_id": "run-1", "metrics": {"task_success_rate": .5, "grasp_success_rate": .8,
            "place_success_rate": .6, "long_horizon_progress_rate": .7, "operation_disturbance_rate": 1.2},
            "coverage": {"resolved_episodes": 10, "planned_episodes": 10},
            "episodes": [{"counts": {"grasp_success": 2, "grasp_total": 3}, "url": URL, "note": URL}], "csrf_token": CSRF}
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "result.json"
            rc, out, _ = self.call(["result", "--run", "run-1", "--json", str(target)], [self.me(), {"items": [run_item()]}, result])
            self.assertEqual(rc, 0)
            data = target.read_text(encoding="utf8")
            self.assert_no_secrets(out + data)
            saved = json.loads(data)
            self.assertEqual(saved["metrics"]["ODR"], 1.2)
            self.assertEqual(saved["result"]["episodes"][0]["counts"]["grasp_success"], 2)
            with self.assertRaises(app.TowerError):
                app.export_result(result, "run-1", target)

    def test_mutation_transport_gate(self):
        app.os.environ["TOWER_SESSION_COOKIE"] = COOKIE
        client = app.Client(execute=False)
        with self.assertRaises(app.TowerError):
            client.request("/submissions", "POST", {})
        client.execute = True
        client.csrf = CSRF
        for method, path in [("DELETE", "/endpoints/endpoint-1"), ("POST", "/auth/login"), ("POST", "/submissions/run-1/cancel")]:
            with self.assertRaises(app.TowerError):
                client.request(path, method, {})

    def test_metric_null_fallback_matches_frontend(self):
        for primary, expected in [(None, .5), (0, 0)]:
            out = io.StringIO()
            result = {"submission_id": "run-1", "metrics": {"task_success_rate": primary, "success_rate": .5,
                "long_horizon_progress_rate": primary, "progress_rate": .5}}
            with contextlib.redirect_stdout(out):
                app.export_result(result, "run-1", None)
            data, _ = json.JSONDecoder().raw_decode(out.getvalue())
            self.assertEqual(data["metrics"]["TSR"], expected)
            self.assertEqual(data["metrics"]["LHPR"], expected)

    def test_http_redirect_and_timeout_never_retry(self):
        for error in (urllib.error.HTTPError(app.BASE + "/me", 302, "redirect", {"Location": URL}, io.BytesIO()),
                      urllib.error.URLError("transport echo " + URL)):
            rc, out, calls = self.call(["whoami"], [error])
            self.assertEqual(rc, 1)
            self.assertEqual(len(calls), 1)
            self.assert_no_secrets(out)
        self.assertIsNone(app.NoRedirect().redirect_request(None, None, 302, "", {}, URL))

    def test_redacts_encoded_and_escaped_urls(self):
        self.models()
        value = {"note": [URL, URL.replace("/", "\\/"), app.urllib.parse.quote(URL, safe=""), "synthetic_private_suffix"],
                 "nested": {"Authorization": "not_public", "csrf_token": CSRF}}
        encoded = json.dumps(app.SAFE.clean(value))
        self.assert_no_secrets(encoded)
        self.assertNotIn("not_public", encoded)

    def test_precheck_failure_suppresses_output(self):
        process = app.subprocess.CompletedProcess([], 1, stdout=URL.encode(), stderr=COOKIE.encode())
        out = io.StringIO()
        with patch.object(app.os, "name", "nt"), patch.object(app.subprocess, "run", return_value=process) as run:
            with contextlib.redirect_stdout(out), self.assertRaises(app.TowerError):
                app.precheck(ENDPOINT, "act")
        self.assert_no_secrets(out.getvalue())
        self.assertNotIn("TOWER_SESSION_COOKIE", run.call_args.kwargs["env"])

    def test_missing_csrf_blocks_execute(self):
        me = self.me()
        del me["csrf_token"]
        rc, _, calls = self.call(["check", "--endpoint", "Fixture", "--execute"], [me, [ENDPOINT], [TRACK]])
        self.assertEqual(rc, 1)
        self.assertTrue(all(c.method == "GET" for c in calls))

    def test_precheck_dry_run_never_subprocess(self):
        with patch.object(app.subprocess, "run", side_effect=AssertionError("precheck forbidden")):
            rc, _, calls = self.call(["queue", "--endpoint", "Fixture", "--precheck", "--model", "act"], self.queue_answers())
        self.assertEqual(rc, 0)
        self.assertTrue(all(c.method == "GET" for c in calls))

    def test_invalid_cli_does_not_echo_secret(self):
        output = io.StringIO()
        with contextlib.redirect_stderr(output), self.assertRaises(SystemExit) as raised:
            app.main(["watch", "--interval", URL])
        self.assertEqual(raised.exception.code, 2)
        self.assertNotIn(URL, output.getvalue())
        for value in ("14", "nan", "inf"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                app.main(["watch", "--interval", value])


if __name__ == "__main__":
    unittest.main(verbosity=2)
