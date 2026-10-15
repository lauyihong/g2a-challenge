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


class VideoResponse:
    def __init__(self, value=b"fixture-mp4", *, status=200, headers=None):
        self.body = io.BytesIO(value)
        self.status = status
        self.headers = {"Content-Type": "video/mp4", "Content-Length": str(len(value))}
        self.headers.update(headers or {})
        self.read_sizes = []

    def read(self, limit):
        if not 0 < limit <= app.VIDEO_BLOCK:
            raise AssertionError("Video must use bounded streaming reads")
        self.read_sizes.append(limit)
        return self.body.read(limit)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.body.close()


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
        if isinstance(answer, VideoResponse):
            return answer
        return Response(answer)


class Tests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(app.os.environ, {}, clear=True))
        self.stack.enter_context(patch.object(app.time, "sleep"))
        self.stack.enter_context(patch.object(socket, "create_connection", side_effect=AssertionError("Network forbidden")))
        self.stack.enter_context(patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden")))
        self.stack.enter_context(patch.object(app.subprocess, "run", side_effect=AssertionError("Subprocess forbidden")))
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
        for secret in (URL, "synthetic_private_suffix", COOKIE, "synthetic_cookie_value", CSRF,
                       "synthetic_password_value", "synthetic_idempotency_value_123456"):
            self.assertNotIn(secret, output)

    def pipeline_args(self, *options):
        return ["submit", "--endpoint", "Fixture", "--out-dir", str(self.tmp / "results"), *options]

    def passed(self):
        return {"preflight_id": "check-1", "status": "passed", "endpoint_id": "endpoint-1",
                "track_id": TRACK["id"], "track_version": TRACK["version"]}

    def result(self):
        return {"submission_id": "run-1", "metrics": {"task_success_rate": .5, "grasp_success_rate": .8,
                "place_success_rate": .6, "long_horizon_progress_rate": .7, "operation_disturbance_rate": 1.2},
                "episodes": [{"counts": {"fixture_count": 2}, "url": URL}], "csrf_token": CSRF}

    def submit_passed_answers(self, before=(), after=None):
        return [self.me(), [ENDPOINT], [TRACK], self.passed(), self.passed(), {"items": list(before)},
                {"unknown_post_schema": True}, {"items": [run_item()] if after is None else after}]

    def http_error(self, status=401):
        return urllib.error.HTTPError(app.BASE + "/fixture", status, "synthetic", {}, io.BytesIO(URL.encode()))

    def video_rows(self, repeats=(1, 2), cameras=None):
        return [{"attempt_id": f"attempt-{repeat:04d}", "trial_index": repeat - 1, "variant": app.VARIANT,
                 # Live shape: rotation is a per-panel list, and each row carries its byte size.
                 "name": app.VIDEO_CAMERAS[camera], "bytes": 1000,
                 "display_rotation_degrees": [180, 180, 0, 0] if camera == "four" else [180]}
                for repeat in repeats for camera in (cameras or app.VIDEO_CAMERAS)]

    def video_args(self, *options):
        return ["videos", "--run", "run-1", "--out-dir", str(self.tmp / "videos"), *options]

    def video_answers(self, rows=None, status="evaluated"):
        return [self.me(), {"items": [run_item(status)]}, self.video_rows() if rows is None else rows]

    def video_dir(self):
        directory = self.tmp / "videos/run-1"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def video_index(self):
        return json.loads((self.tmp / "videos/run-1/index.json").read_text(encoding="utf-8"))

    def test_videos_list_repeat_and_cameras_without_download_or_writes(self):
        rc, out, calls = self.call(self.video_args("--list"), self.video_answers())
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(calls), 3)
        self.assertIn("REPEAT", out)
        self.assertIn("attempt-", out)
        self.assertNotIn("attempt-0001", out)
        self.assertIn(app.VARIANT, out)
        for camera in app.VIDEO_CAMERAS:
            self.assertIn(camera, out)
        self.assertFalse((self.tmp / "videos").exists())
        rows = app.parse_videos(self.video_rows(repeats=(2, 1)))
        self.assertEqual([row["repeat"] for row in rows], [1] * 5 + [2] * 5)

    def test_videos_default_four_streamed_index_and_part_finalize(self):
        first, second = VideoResponse(), VideoResponse(b"second-video")
        rc, out, calls = self.call(self.video_args(), self.video_answers() + [first, second])
        self.assertEqual(rc, 0, out)
        self.assertEqual([c.full_url for c in calls[3:]], [app.BASE + f"/videos/attempt-{n:04d}/video-four_camera_rollout.mp4" for n in (1, 2)])
        self.assertTrue(all(c.method == "GET" for c in calls))
        directory = self.video_dir()
        self.assertEqual(sorted(p.name for p in directory.glob("*.mp4")), ["repeat01_four.mp4", "repeat02_four.mp4"])
        self.assertEqual(list(directory.glob("*.part")), [])
        index = self.video_index()
        self.assertEqual(index["submission_id"], "run-1")
        for record in index["files"]:
            content = (directory / record["filename"]).read_bytes()
            self.assertEqual(record["bytes"], len(content))
            self.assertEqual(record["sha256"], app.hashlib.sha256(content).hexdigest())
            self.assertEqual(record["display_rotation_degrees"], [180, 180, 0, 0])
        self.assertTrue(first.read_sizes)
        self.assertTrue(first.body.closed)
        self.assertIn("已完成 2，未完成 0", out)
        self.assert_no_secrets(out + json.dumps(index))

    def test_videos_all_and_multiple_episode_filters(self):
        rows = self.video_rows(repeats=(1, 2, 3))
        rc, out, calls = self.call(self.video_args("--camera", "all", "--episode", "1", "--episode", "3"),
                                   self.video_answers(rows) + [VideoResponse() for _ in range(10)])
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(calls), 13)
        files = self.video_index()["files"]
        self.assertEqual({row["repeat"] for row in files}, {1, 3})
        self.assertEqual({row["camera"] for row in files}, set(app.VIDEO_CAMERAS))
        self.assertEqual(len(list(self.video_dir().glob("*.mp4"))), 10)

    def test_videos_single_camera_and_failed_run_allowed(self):
        rc, out, calls = self.call(self.video_args("--camera", "left_back", "--episode", "2"),
                                   self.video_answers(status="failed") + [VideoResponse()])
        self.assertEqual(rc, 0, out)
        self.assertTrue(calls[-1].full_url.endswith("/attempt-0002/video-left_back_camera.mp4"))
        self.assertEqual(self.video_index()["files"][0]["camera"], "left_back")

    def test_videos_empty_list_and_empty_download(self):
        rc, out, calls = self.call(self.video_args("--list"), self.video_answers([]))
        self.assertEqual(rc, 0, out)
        self.assertIn("无记录", out)
        self.assertFalse((self.tmp / "videos").exists())
        rc, out, calls = self.call(self.video_args(), self.video_answers([]))
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(calls), 3)
        self.assertEqual(self.video_index()["files"], [])
        self.assertIn("已完成 0，未完成 0", out)

    def test_videos_existing_same_size_skips_body_and_keeps_other_files(self):
        directory = self.video_dir()
        target = directory / "repeat01_four.mp4"
        target.write_bytes(b"original-mp4")
        keep = directory / "unrelated.mp4"
        keep.write_bytes(b"keep")
        response = VideoResponse(b"original-mp4")
        rc, out, _ = self.call(self.video_args(), self.video_answers(self.video_rows((1,))) + [response])
        self.assertEqual(rc, 0, out)
        self.assertEqual(response.read_sizes, [])
        self.assertEqual(target.read_bytes(), b"original-mp4")
        self.assertEqual(keep.read_bytes(), b"keep")
        self.assertIn("跳过 repeat01_four.mp4", out)

    def test_videos_conflicting_existing_file_is_not_overwritten(self):
        target = self.video_dir() / "repeat01_four.mp4"
        target.write_bytes(b"keep")
        rc, out, calls = self.call(self.video_args(), self.video_answers() + [VideoResponse()])
        self.assertEqual(rc, 1)
        self.assertEqual(len(calls), 4)
        self.assertEqual(target.read_bytes(), b"keep")
        self.assertIn("不会覆盖", out)
        self.assertIn("已完成 0，未完成 2", out)

    def test_videos_range_resume_and_server_ignores_range(self):
        directory = self.video_dir()
        for status in (206, 200):
            with self.subTest(status=status):
                part = directory / "repeat01_four.mp4.part"
                part.write_bytes(b"first")
                body = b"-rest" if status == 206 else b"first-rest"
                response = VideoResponse(body, status=status, headers={"Content-Range": "bytes 5-9/10"} if status == 206 else {})
                rc, out, calls = self.call(self.video_args(), self.video_answers(self.video_rows((1,))) + [response])
                self.assertEqual(rc, 0, out)
                self.assertEqual(calls[-1].get_header("Range"), "bytes=5-")
                target = directory / "repeat01_four.mp4"
                self.assertEqual(target.read_bytes(), b"first-rest")
                self.assertFalse(part.exists())
                target.unlink()

    def test_videos_invalid_range_preserves_partial(self):
        part = self.video_dir() / "repeat01_four.mp4.part"
        for value in ("bytes 0-4/10", "bytes 5-8/10", "bytes 5-10/*"):
            part.write_bytes(b"first")
            response = VideoResponse(b"-rest", status=206, headers={"Content-Range": value})
            rc, out, _ = self.call(self.video_args(), self.video_answers() + [response])
            self.assertEqual(rc, 1)
            self.assertEqual(part.read_bytes(), b"first")
            self.assertFalse(part.with_suffix("").exists())

    def test_videos_incomplete_body_stays_part_and_can_resume(self):
        response = VideoResponse(b"first", headers={"Content-Length": "10"})
        rc, out, _ = self.call(self.video_args(), self.video_answers(self.video_rows((1,))) + [response])
        self.assertEqual(rc, 1)
        part = self.video_dir() / "repeat01_four.mp4.part"
        self.assertEqual(part.read_bytes(), b"first")
        self.assertFalse(part.with_suffix("").exists())
        response = VideoResponse(b"-rest", status=206, headers={"Content-Range": "bytes 5-9/10"})
        rc, out, _ = self.call(self.video_args(), self.video_answers(self.video_rows((1,))) + [response])
        self.assertEqual(rc, 0, out)
        self.assertEqual(part.with_suffix("").read_bytes(), b"first-rest")

    def test_videos_non_video_content_type_stops_before_writing(self):
        for kind in ("text/html", "application/json", "application/octet-stream", ""):
            response = VideoResponse(URL.encode(), headers={"Content-Type": kind})
            rc, out, calls = self.call(self.video_args(), self.video_answers() + [response])
            self.assertEqual(rc, 1)
            self.assertEqual(len(calls), 4)
            self.assertEqual(response.read_sizes, [])
            self.assertEqual(list(self.video_dir().glob("*.mp4*")), [])
            self.assertIn("Content-Type", out)
            self.assert_no_secrets(out)

    def test_videos_account_401_renews_once_in_binary_get(self):
        self.write_account()
        rows = self.video_rows((1,))
        answers = [{}] + self.video_answers(rows) + [self.http_error(), {}, VideoResponse()]
        rc, out, calls = self.call(self.video_args(), answers, authenticated=False)
        self.assertEqual(rc, 0, out)
        self.assertEqual(sum(c.full_url.endswith("/auth/login") for c in calls), 2)
        self.assertEqual(calls[-3].full_url, calls[-1].full_url)
        self.assertEqual(calls[-3].method, "GET")
        self.assert_no_secrets(out + json.dumps(self.video_index()))

    def test_videos_second_401_and_cookie_401_stop(self):
        self.write_account()
        answers = [{}] + self.video_answers() + [self.http_error(), {}, self.http_error()]
        rc, out, calls = self.call(self.video_args(), answers, authenticated=False)
        self.assertEqual(rc, 1)
        self.assertEqual(len(calls), 7)
        self.assertEqual(sum(c.full_url.endswith("/auth/login") for c in calls), 2)
        self.assertIn("已完成 0，未完成 2", out)
        rc, out, calls = self.call(self.video_args(), self.video_answers() + [self.http_error()])
        self.assertEqual(rc, 1)
        self.assertEqual(len(calls), 4)
        self.assert_no_secrets(out)

    def test_videos_403_429_other_errors_stop_and_keep_completed_index(self):
        for status in (403, 429, 500, 302, 416):
            rc, out, calls = self.call(self.video_args(), self.video_answers() + [VideoResponse(), self.http_error(status)])
            self.assertEqual(rc, 1)
            self.assertEqual(len(calls), 5)
            self.assertIn(f"HTTP {status}", out)
            self.assertIn("已完成 1，未完成 1", out)
            self.assertEqual(len(self.video_index()["files"]), 1)
            self.assert_no_secrets(out)

    def test_videos_index_allowlist_redacts_synthetic_credentials(self):
        rows = self.video_rows((1,), ("four",))
        rows[0].update(variant=URL + " " + COOKIE + " " + CSRF + " synthetic_password_value",
                       password="synthetic_password_value", cookie=COOKIE, url=URL)
        rc, out, _ = self.call(self.video_args(), self.video_answers(rows) + [VideoResponse()])
        self.assertEqual(rc, 0, out)
        data = self.video_index()
        self.assert_no_secrets(out + json.dumps(data))
        self.assertEqual(set(data["files"][0]), {"repeat", "attempt_id", "variant", "camera", "filename",
                                               "bytes", "sha256", "display_rotation_degrees"})

    def test_videos_2gib_limit_declared_and_streamed(self):
        response = VideoResponse(b"", headers={"Content-Length": str(app.MAX_VIDEO_BYTES + 1)})
        rc, out, _ = self.call(self.video_args(), self.video_answers() + [response])
        self.assertEqual(rc, 1)
        self.assertEqual(response.read_sizes, [])
        response = VideoResponse(b"12345")
        del response.headers["Content-Length"]
        with patch.object(app, "MAX_VIDEO_BYTES", 4):
            rc, out, _ = self.call(self.video_args(), self.video_answers() + [response])
        self.assertEqual(rc, 1)
        self.assertFalse((self.video_dir() / "repeat01_four.mp4").exists())
        self.assertLessEqual((self.video_dir() / "repeat01_four.mp4.part").stat().st_size, 4)

    def test_videos_unknown_length_stream_and_existing_size_unknown(self):
        response = VideoResponse()
        del response.headers["Content-Length"]
        rc, out, _ = self.call(self.video_args(), self.video_answers(self.video_rows((1,))) + [response])
        self.assertEqual(rc, 0, out)
        response = VideoResponse()
        del response.headers["Content-Length"]
        rc, out, _ = self.call(self.video_args(), self.video_answers(self.video_rows((1,))) + [response])
        self.assertEqual(rc, 1)
        self.assertEqual(response.read_sizes, [])

    def test_videos_rejects_nonterminal_and_unknown_episode(self):
        for status in ("queued", "running", "unfinished"):
            rc, out, calls = self.call(self.video_args(), [self.me(), {"items": [run_item(status)]}])
            self.assertEqual(rc, 1)
            self.assertEqual(len(calls), 2)
        rc, out, calls = self.call(self.video_args("--episode", "3"), self.video_answers())
        self.assertEqual(rc, 1)
        self.assertEqual(len(calls), 3)
        self.assertFalse((self.tmp / "videos").exists())

    def test_videos_schema_errors_and_filename_collisions_stop(self):
        row = self.video_rows((1,), ("four",))[0]
        for payload in ({"items": []}, [None], [{**row, "trial_index": -1}], [{**row, "trial_index": True}],
                        [{**row, "name": "unknown.mp4"}], [row, row],
                        [row, {**row, "attempt_id": "different-attempt"}]):
            rc, out, calls = self.call(self.video_args(), self.video_answers(payload))
            self.assertEqual(rc, 1)
            self.assertEqual(len(calls), 3)
            self.assertFalse((self.tmp / "videos").exists())

    def test_videos_attempt_id_url_encoded(self):
        row = self.video_rows((1,), ("four",))[0]
        row["attempt_id"] = "attempt/with space?#%"
        rc, out, calls = self.call(self.video_args(), self.video_answers([row]) + [VideoResponse()])
        self.assertEqual(rc, 0, out)
        self.assertIn("/videos/attempt%2Fwith%20space%3F%23%25/", calls[-1].full_url)
        self.assertNotIn("/admin", calls[-1].full_url)

    def test_videos_preserves_other_index_records_and_rejects_foreign_index(self):
        rows = self.video_rows((1,))
        for camera in ("four", "left_back"):
            rc, out, _ = self.call(self.video_args("--camera", camera), self.video_answers(rows) + [VideoResponse()])
            self.assertEqual(rc, 0, out)
        self.assertEqual(len(self.video_index()["files"]), 2)
        index = self.video_dir() / "index.json"
        index.write_text('{"unrelated": true}', encoding="utf-8")
        rc, out, calls = self.call(self.video_args(), self.video_answers(rows))
        self.assertEqual(rc, 1)
        self.assertEqual(len(calls), 3)
        self.assertEqual(index.read_text(encoding="utf-8"), '{"unrelated": true}')

    def test_videos_request_spacing_includes_binary_and_retry(self):
        self.write_account()
        with patch.object(app.time, "monotonic", return_value=100), patch.object(app.time, "sleep") as sleep:
            rc, out, calls = self.call(self.video_args(), [{}] + self.video_answers() +
                                       [self.http_error(), {}, VideoResponse(), VideoResponse()], authenticated=False)
        self.assertEqual(rc, 0, out)
        self.assertEqual(sleep.call_count, len(calls) - 1)
        self.assertTrue(all(call.args == (1.05,) for call in sleep.call_args_list))

    def test_videos_multiblock_stream_and_transport_interruption(self):
        content = b"x" * (app.VIDEO_BLOCK + 17)
        response = VideoResponse(content)
        rc, out, _ = self.call(self.video_args(), self.video_answers(self.video_rows((1,))) + [response])
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(response.read_sizes), 3)
        target = self.video_dir() / "repeat01_four.mp4"
        self.assertEqual(target.read_bytes(), content)
        target.unlink()
        response = VideoResponse(headers={"Content-Length": "10"})
        with patch.object(response, "read", side_effect=[b"first", app.http.client.IncompleteRead(b"")]):
            rc, out, calls = self.call(self.video_args(), self.video_answers(self.video_rows((1,))) + [response])
        self.assertEqual(rc, 1)
        self.assertEqual(len(calls), 4)
        self.assertFalse(target.exists())
        self.assertEqual(target.with_suffix(".mp4.part").read_bytes(), b"first")
        self.assertTrue(response.body.closed)

    def test_videos_existing_index_attempt_conflict_preserves_file(self):
        rows = self.video_rows((1,))
        rc, out, _ = self.call(self.video_args(), self.video_answers(rows) + [VideoResponse()])
        self.assertEqual(rc, 0, out)
        original = (self.video_dir() / "index.json").read_bytes()
        rows = [{**row, "attempt_id": "new-attempt"} for row in rows]
        rc, out, calls = self.call(self.video_args(), self.video_answers(rows))
        self.assertEqual(rc, 1)
        self.assertEqual(len(calls), 3)
        self.assertEqual((self.video_dir() / "index.json").read_bytes(), original)
        self.assertEqual((self.video_dir() / "repeat01_four.mp4").read_bytes(), b"fixture-mp4")

    def test_videos_auth_or_list_error_reports_unknown_remaining(self):
        for answers in ([self.http_error(401)], [self.me(), {"items": [run_item()]}, self.http_error(403)]):
            rc, out, calls = self.call(self.video_args(), answers)
            self.assertEqual(rc, 1)
            self.assertEqual(len(calls), len(answers))
            self.assertIn("已完成 0，未完成 未知", out)
            self.assert_no_secrets(out)

    def test_videos_resume_401_keeps_range_header(self):
        self.write_account()
        part = self.video_dir() / "repeat01_four.mp4.part"
        part.write_bytes(b"first")
        answers = [{}] + self.video_answers(self.video_rows((1,))) + [self.http_error(), {},
                    VideoResponse(b"-rest", status=206, headers={"Content-Range": "bytes 5-9/10"})]
        rc, out, calls = self.call(self.video_args(), answers, authenticated=False)
        self.assertEqual(rc, 0, out)
        self.assertEqual([calls[i].get_header("Range") for i in (-3, -1)], ["bytes=5-", "bytes=5-"])
        self.assertEqual(part.with_suffix("").read_bytes(), b"first-rest")

    def test_submit_videos_four_runs_after_result_export(self):
        answers = self.submit_passed_answers() + [self.result(), self.video_rows((1,)), VideoResponse()]
        rc, out, calls = self.call(self.pipeline_args("--execute", "--videos", "four"), answers)
        self.assertEqual(rc, 0, out)
        self.assertEqual([c.full_url.removeprefix(app.BASE) for c in calls[-3:]],
                         ["/submissions/run-1/results", "/submissions/run-1/videos", "/videos/attempt-0001/video-four_camera_rollout.mp4"])
        self.assertTrue((self.tmp / "results/videos/run-1/repeat01_four.mp4").exists())
        self.assertEqual(len(list((self.tmp / "results").glob("Fixture_*.json"))), 1)
        self.assertLess(out.index("结果文件"), out.index("下载 repeat01_four.mp4"))

    def test_submit_videos_dry_run_and_failure_preserve_result(self):
        rc, out, calls = self.call(self.pipeline_args("--videos", "all"),
                                   [self.me(), [ENDPOINT], [TRACK], self.passed(), {"items": []}])
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(calls), 5)
        self.assertFalse((self.tmp / "results").exists())
        rc, out, calls = self.call(self.pipeline_args("--execute", "--videos", "four"),
                                   self.submit_passed_answers() + [self.result(), self.video_rows(), self.http_error(403)])
        self.assertEqual(rc, 1)
        self.assertEqual(len(list((self.tmp / "results").glob("Fixture_*.json"))), 1)
        self.assertIn("已完成 0，未完成 2", out)

    def test_videos_parser_defaults_and_repeat_validation(self):
        args = app.parser().parse_args(["videos", "--run", "run-1"])
        self.assertEqual((args.camera, args.episode, args.out_dir), ("four", None, "official_results/videos"))
        for value in ("0", "-1", "1.5"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                app.parser().parse_args(["videos", "--run", "run-1", "--episode", value])

    def test_submit_complete_success_and_progress_changes(self):
        app.os.environ["TOWER_IDEMPOTENCY_KEY"] = "synthetic_idempotency_value_123456"
        old = run_item(submission_id="old-run")
        queued = run_item("queued", episodes={"resolved": 0, "planned": 10})
        running = run_item("running", episodes={"resolved": 2, "planned": 10})
        more = run_item("running", episodes={"resolved": 3, "planned": 10})
        answers = [self.me(), [ENDPOINT], [TRACK], None, {"preflight_id": "check-1"},
                   {"preflight_id": "check-1", "status": "checking"}, self.passed(), self.passed(),
                   {"items": [old]}, {"unverified_response": "ignored"}, {"items": [old, queued]},
                   {"items": [old, queued]}, {"items": [old, running]}, {"items": [old, more]},
                   {"items": [old, run_item()]}, self.result()]
        rc, out, calls = self.call(self.pipeline_args("--execute"), answers)
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(calls), len(answers))
        posts = [c for c in calls if c.method == "POST"]
        self.assertEqual([c.full_url.removeprefix(app.BASE) for c in posts],
                         ["/endpoints/endpoint-1/preflights", "/submissions"])
        self.assertEqual(json.loads(posts[0].data), {"track_id": TRACK["id"], "track_version": TRACK["version"]})
        self.assertEqual(json.loads(posts[1].data), {"team_id": "team-1", "endpoint_id": "endpoint-1",
                         "track_id": TRACK["id"], "track_version": TRACK["version"], "model_name": "Fixture"})
        self.assertEqual(posts[1].get_header("Idempotency-key"), app.os.environ["TOWER_IDEMPOTENCY_KEY"])
        files = list((self.tmp / "results").glob("Fixture_run-1_*Z.json"))
        self.assertEqual(len(files), 1)
        saved = json.loads(files[0].read_text(encoding="utf-8"))
        self.assertEqual(saved["metrics"], {"TSR": .5, "GSR": .8, "PSR": .6, "LHPR": .7, "ODR": 1.2})
        self.assertEqual(saved["result"]["episodes"][0]["counts"]["fixture_count"], 2)
        log = (self.tmp / "results/run-1.log").read_text(encoding="utf-8")
        entries = [json.loads(line) for line in log.splitlines()]
        self.assertEqual([e["status"] for e in entries], ["queued", "running", "running", "evaluated", "evaluated"])
        self.assertEqual([e["progress"]["resolved"] for e in entries], [0, 2, 3, 10, 10])
        self.assertTrue(all(e["time"].endswith("Z") for e in entries))
        self.assertEqual(entries[-1]["metrics"], saved["metrics"])
        self.assert_no_secrets(out + log + files[0].read_text(encoding="utf-8"))

    def test_submit_passed_skips_check_and_ignores_post_schema(self):
        answers = self.submit_passed_answers() + [self.result()]
        # Even a null POST response must not lead to a second submission.
        answers[6] = None
        rc, out, calls = self.call(self.pipeline_args("--execute"), answers)
        self.assertEqual(rc, 0, out)
        self.assertIn("跳过 Check", out)
        self.assertEqual([c.full_url for c in calls if c.method == "POST"], [app.BASE + "/submissions"])

    def test_submit_check_failed_stops_with_scrubbed_details(self):
        failed = {"preflight_id": "check-1", "status": "failed", "variants": [{"failure": {
            "code": "endpoint_disconnected", "message": URL + " " + CSRF}}]}
        for immediate in (False, True):
            answers = [self.me(), [ENDPOINT], [TRACK], {}, failed] if immediate else [
                self.me(), [ENDPOINT], [TRACK], {}, {"preflight_id": "check-1"}, failed]
            rc, out, calls = self.call(self.pipeline_args("--execute"), answers)
            self.assertEqual(rc, 1)
            self.assertIn("endpoint_disconnected", out)
            self.assertEqual(len(calls), len(answers))
            self.assertEqual(sum(c.method == "POST" for c in calls), 1)
            self.assertFalse(any(c.full_url == app.BASE + "/submissions" for c in calls))
            self.assert_no_secrets(out)

    def test_submit_cannot_identify_new_run_never_reposts(self):
        old = run_item(submission_id="old-run")
        for after in ([old], [old, run_item(model_name="Other")],
                      [old, run_item(), run_item(submission_id="another-new")]):
            rc, out, calls = self.call(self.pipeline_args("--execute"), self.submit_passed_answers([old], after))
            self.assertEqual(rc, 1)
            self.assertIn("runs 核实", out)
            self.assertEqual(len(calls), 8)
            self.assertEqual(sum(c.method == "POST" for c in calls), 1)
            self.assertFalse((self.tmp / "results").exists())

    def test_submit_evaluation_failed_no_retry_and_log_allowlist(self):
        secret = "synthetic_password_value"
        failed = run_item("failed", episodes={"resolved": 4, "planned": 10}, retry_allowed=True,
                          retry_reason=URL + " " + secret + " " + CSRF,
                          password=secret, failure={"cookie": COOKIE, "url": URL})
        rc, out, calls = self.call(self.pipeline_args("--execute"), self.submit_passed_answers(after=[failed]))
        self.assertEqual(rc, 1)
        self.assertIn("retry_allowed", out)
        self.assertIn("retry_reason", out)
        self.assertIn("tower retry --run run-1 --execute", out)
        self.assertEqual(sum(c.method == "POST" for c in calls), 1)
        log = (self.tmp / "results/run-1.log").read_text(encoding="utf-8")
        self.assertEqual(set(json.loads(log)), {"time", "status", "progress"})
        self.assert_no_secrets(out + log)
        for field in ("url", "cookie", "csrf", "password", "retry_reason"):
            self.assertNotIn(field, log)

    def test_submit_resume_only_reads_appends_and_does_not_overwrite(self):
        target = self.tmp / "results"
        target.mkdir()
        prior = '{"time":"earlier","status":"queued","progress":{"resolved":0,"planned":10}}\n'
        (target / "run-1.log").write_text(prior, encoding="utf-8")
        keep = target / "keep.json"
        keep.write_text("existing", encoding="utf-8")
        queued = run_item("queued", episodes={"resolved": 0, "planned": 10})
        args = ["submit", "--resume", "run-1", "--execute", "--out-dir", str(target)]
        rc, out, calls = self.call(args, [self.me(), {"items": [queued]}, {"items": [run_item()]}, self.result()])
        self.assertEqual(rc, 0, out)
        self.assertTrue(all(c.method == "GET" for c in calls))
        self.assertEqual([c.full_url.removeprefix(app.BASE) for c in calls],
                         ["/me", "/submissions", "/submissions", "/submissions/run-1/results"])
        self.assertEqual(keep.read_text(encoding="utf-8"), "existing")
        self.assertTrue((target / "run-1.log").read_text(encoding="utf-8").startswith(prior))

    def test_submit_dry_run_no_posts_no_poll_no_precheck(self):
        for latest in (None, {}, {"preflight_id": "check-1", "status": "failed"}, self.passed()):
            answers = [self.me(), [ENDPOINT], [TRACK], latest, {"items": []}]
            rc, out, calls = self.call(self.pipeline_args("--precheck", "--model", "act"), answers)
            self.assertEqual(rc, 0, out)
            self.assertEqual(len(calls), 5)
            self.assertTrue(all(c.method == "GET" for c in calls))
            self.assertIn('"path": "/api/v1/submissions"', out)
            self.assertEqual('"path": "/api/v1/endpoints/endpoint-1/preflights"' in out, latest != self.passed())
            self.assertFalse((self.tmp / "results").exists())

    def test_submit_resume_dry_run_one_snapshot(self):
        rc, out, calls = self.call(["submit", "--resume", "run-1", "--out-dir", str(self.tmp / "results")],
                                   [self.me(), {"items": [run_item("running")]}])
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(calls), 2)
        self.assertIn("DRY-RUN", out)
        self.assertFalse((self.tmp / "results").exists())

    def test_submit_resume_filename_collision_never_overwrites(self):
        target = self.tmp / "results"
        args = ["submit", "--resume", "run-1", "--execute", "--out-dir", str(target)]
        fixed = app.datetime(2026, 10, 15, tzinfo=app.timezone.utc)
        with patch.object(app, "datetime") as clock:
            clock.now.return_value = fixed
            rc, out, _ = self.call(args, [self.me(), {"items": [run_item()]}, self.result()])
            self.assertEqual(rc, 0, out)
            file = next(target.glob("*.json"))
            original = file.read_bytes()
            changed = {**self.result(), "metrics": {"task_success_rate": .9}}
            rc, out, calls = self.call(args, [self.me(), {"items": [run_item()]}, changed])
        self.assertEqual(rc, 1)
        self.assertIn("不会覆盖", out)
        self.assertEqual(file.read_bytes(), original)
        self.assertTrue(all(c.method == "GET" for c in calls))

    def test_submit_output_paths_and_missing_auth_stop_before_posts(self):
        for directory in (app.ROOT / "submission", app.RAW_SITE / "nested"):
            rc, out, calls = self.call(["submit", "--endpoint", "Fixture", "--execute", "--out-dir", str(directory)], [self.me()])
            self.assertEqual(rc, 1)
            self.assertEqual(len(calls), 1)
        app.os.environ.pop("TOWER_SESSION_COOKIE", None)
        rc, _, calls = self.call(self.pipeline_args(), authenticated=False)
        self.assertEqual(rc, 1)
        self.assertEqual(calls, [])

    def test_submit_resume_renews_session_during_polling(self):
        self.write_account()
        answers = [{}, self.me(), {"items": [run_item("running")]}, self.http_error(), {},
                   {"items": [run_item()]}, self.result()]
        rc, out, calls = self.call(["submit", "--resume", "run-1", "--execute", "--out-dir", str(self.tmp / "results")],
                                   answers, authenticated=False)
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(calls), len(answers))
        self.assertEqual([c.full_url.removeprefix(app.BASE) for c in calls if c.method == "POST"],
                         ["/auth/login", "/auth/login"])
        self.assert_no_secrets(out + (self.tmp / "results/run-1.log").read_text(encoding="utf-8"))

    def test_submit_unknown_qualification_and_binding_stop(self):
        for latest in ([{}], {"message": "unknown"}, {"preflight_id": "check-1", "status": "new"},
                       {**self.passed(), "track_version": "wrong"}):
            rc, out, calls = self.call(self.pipeline_args("--execute"), [self.me(), [ENDPOINT], [TRACK], latest])
            self.assertEqual(rc, 1)
            self.assertEqual(len(calls), 4)
            self.assertTrue(all(c.method == "GET" for c in calls))

    def test_submit_capacity_and_precheck_refresh(self):
        full = {"items": [run_item("queued", submission_id=f"run-{i}") for i in range(6)]}
        answers = [self.me(), [ENDPOINT], [TRACK], self.passed(), self.passed(), full]
        rc, _, calls = self.call(self.pipeline_args("--execute"), answers)
        self.assertEqual(rc, 1)
        self.assertTrue(all(c.method == "GET" for c in calls))
        answers[-1:] = [{"items": []}, self.passed(), full]
        with patch.object(app, "precheck") as handshake:
            rc, _, calls = self.call(self.pipeline_args("--execute", "--precheck", "--model", "act"), answers)
        handshake.assert_called_once_with(ENDPOINT, "act")
        self.assertEqual(rc, 1)
        self.assertTrue(all(c.method == "GET" for c in calls))

    def test_submit_timeout_and_unverified_run_state_stop(self):
        with patch.object(app, "wait_interval", side_effect=app.TowerError("等待超时；只停止本地等待")):
            rc, out, calls = self.call(self.pipeline_args("--execute"), self.submit_passed_answers(after=[run_item("queued")]))
        self.assertEqual(rc, 1)
        self.assertIn("submit --resume run-1", out)
        self.assertEqual(len(calls), 8)
        entries = (self.tmp / "results/run-1.log").read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(entries[-1])["status"], "timeout")
        for state in ("unfinished", "new_status"):
            rc, _, calls = self.call(["submit", "--resume", "run-1", "--execute", "--out-dir", str(self.tmp / "results")],
                                      [self.me(), {"items": [run_item(state)]}])
            self.assertEqual(rc, 1)
            self.assertEqual(len(calls), 2)

    def test_wait_deadline_and_poll_interval(self):
        with patch.object(app.time, "monotonic", side_effect=[10, 15]), patch.object(app.time, "sleep") as sleep:
            with self.assertRaises(app.TowerError):
                app.wait_interval(60, 15)
            sleep.assert_called_once_with(5)
        with patch.object(app.time, "monotonic", side_effect=[10, 70]), patch.object(app.time, "sleep") as sleep:
            app.wait_interval(60, 100)
            sleep.assert_called_once_with(60)

    def test_submit_parser_limits_and_exclusive_source(self):
        args = app.parser().parse_args(["submit", "--endpoint", "Fixture"])
        self.assertEqual((args.check_interval, args.watch_interval, args.timeout_hours), (15, 60, 12))
        for argv in (["submit"], ["submit", "--endpoint", "Fixture", "--resume", "run-1"],
                     self.pipeline_args("--watch-interval", "14"), self.pipeline_args("--check-interval", "nan"),
                     self.pipeline_args("--timeout-hours", "0")):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                app.parser().parse_args(argv)

    def test_account_get_401_renews_once_and_retries_same_get(self):
        self.write_account()
        answers = [{}, self.me(), self.http_error(), {}, {"items": [run_item()]}]
        rc, out, calls = self.call(["runs"], answers, authenticated=False)
        self.assertEqual(rc, 0, out)
        self.assertEqual([c.full_url.removeprefix(app.BASE) for c in calls],
                         ["/auth/login", "/me", "/submissions", "/auth/login", "/submissions"])
        self.assert_no_secrets(out)

    def test_account_consecutive_get_401_stops(self):
        self.write_account()
        answers = [{}, self.me(), self.http_error(), {}, self.http_error()]
        rc, out, calls = self.call(["runs"], answers, authenticated=False)
        self.assertEqual(rc, 1)
        self.assertEqual(len(calls), 5)
        self.assertEqual(sum(c.full_url.endswith("/auth/login") for c in calls), 2)
        self.assert_no_secrets(out)

    def test_account_post_401_never_renews_or_reposts(self):
        self.write_account()
        answers = [{}] + self.submit_passed_answers()[:6] + [self.http_error()]
        rc, out, calls = self.call(self.pipeline_args("--execute"), answers, authenticated=False)
        self.assertEqual(rc, 1)
        self.assertIn("runs 核实", out)
        self.assertEqual(len(calls), len(answers))
        self.assertEqual(sum(c.full_url.endswith("/auth/login") for c in calls), 1)
        self.assertEqual(sum(c.method == "POST" and c.full_url.endswith("/submissions") for c in calls), 1)
        self.assert_no_secrets(out)

    def test_account_refresh_updates_csrf_before_later_post(self):
        self.write_account()
        new_me = {**self.me(), "csrf_token": "synthetic_new_csrf"}
        answers = [{}, self.me(), [ENDPOINT], self.http_error(), {}, [TRACK], new_me, {"preflight_id": "check-1"}]
        rc, out, calls = self.call(["check", "--endpoint", "Fixture", "--execute"], answers, authenticated=False)
        self.assertEqual(rc, 0, out)
        self.assertEqual(calls[-1].get_header("X-csrf-token"), "synthetic_new_csrf")
        self.assertIsNone(calls[4].get_header("X-csrf-token"))
        self.assertNotIn("synthetic_new_csrf", out)
        self.assert_no_secrets(out)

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
