#!/usr/bin/env python3
"""TOWER submission CLI. Python >=3.10, standard library only.

All mutations are dry-run unless --execute is supplied. Auth comes from the
account file the user keeps in submission/TOWER_ACCOUNT_PRIVATE.txt (login with
email + password, session kept in memory only) or from TOWER_SESSION_COOKIE.
No registration/captcha handling, POST retries, or remote-code execution.
Account-authenticated GETs may renew an expired session once per request.
See submission_automation_20261015/API_NOTES.md for the static evidence.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import http.client
import http.cookiejar
import json
import math
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
SHEET = ROOT / "submission" / "TASK32_MODELS_PRIVATE.txt"
ACCOUNT = ROOT / "submission" / "TOWER_ACCOUNT_PRIVATE.txt"
RAW_SITE = ROOT / "submission_automation_20261015" / "raw_site"
ORIGIN = "https://challenge.tower-benchmark.com"
BASE = ORIGIN + "/api/v1"
VARIANT = "task3-2_vertical_stacking_2"
ACTIVE = {"queued", "running"}
RUN_STATES = ACTIVE | {"evaluated", "unfinished", "failed"}
CHECK_STATES = {"queued", "checking", "passed", "failed"}
MASK = "[REDACTED]"
VIDEO_CAMERAS = {
    "four": "video-four_camera_rollout.mp4",
    "back_wrist": "video-back_wrist_camera.mp4",
    "left_wrist": "video-left_wrist_camera.mp4",
    "left_back": "video-left_back_camera.mp4",
    "right_front": "video-right_front_camera.mp4",
}
MAX_VIDEO_BYTES = 2 * 1024**3
VIDEO_BLOCK = 1024 * 1024
MUTATIONS = (
    r"/teams/[A-Za-z0-9_-]+/endpoints",
    r"/endpoints/[A-Za-z0-9_-]+/preflights",
    r"/submissions",
    r"/submissions/[A-Za-z0-9_-]+/retry",
)


class TowerError(Exception):
    pass


class SessionExpired(TowerError):
    pass


class Redactor:
    """Scrub known secrets, URLs, and secret-bearing JSON fields before output."""
    def __init__(self):
        self.secrets: set[str] = set()

    def add(self, value):
        if isinstance(value, str) and value:
            self.secrets.add(value)
            self.secrets.add(urllib.parse.quote(value, safe=""))
            self.secrets.add(value.replace("/", "\\/"))

    def url(self, value):
        self.add(value)
        # Also redact a secret route suffix if a diagnostic echoes only it.
        path = urllib.parse.urlsplit(value).path
        if "/policy/" in path:
            self.add(path)
            self.add(path.rstrip("/").rsplit("/", 1)[-1])

    def text(self, value):
        text = str(value)
        for secret in sorted(self.secrets, key=len, reverse=True):
            text = text.replace(secret, MASK)
        text = re.sub(r"(?i)(?:https?|wss?)://[^\s<>\"']+", MASK, text)
        text = re.sub(r"(?i)(?:https?|wss?)%3a%2f%2f[^\s\"']+", MASK, text)
        text = re.sub(r"(?i)(?:https?|wss?):\\/\\/[^\s\"']+", MASK, text)
        # Avoid terminal escape/control injection from names or server logs.
        return re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "?", text)

    def clean(self, value):
        if isinstance(value, dict):
            return {
                self.text(k): MASK if re.search(
                    r"(?i)(url|uri|cookie|csrf|token|password|secret|authorization|api.?key|idempotency)", str(k)
                ) else self.clean(v)
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [self.clean(v) for v in value]
        return self.text(value) if isinstance(value, str) else value


SAFE = Redactor()


def say(value):
    if isinstance(value, (dict, list)):
        print(json.dumps(SAFE.clean(value), ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(SAFE.text(value))


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", value):
        raise TowerError("服务端 ID 格式无法识别；已停止，未发送后续请求。")
    return value


def route(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value):
        raise TowerError("--model 只能是路由名，不能传 URL。")
    return value


def load_models():
    """Same /policy/<route>/<secret> matching convention as the PS1 checker."""
    try:
        text = SHEET.read_text(encoding="utf-8-sig")
    except OSError:
        raise TowerError("无法读取本地 submission/TASK32_MODELS_PRIVATE.txt。") from None
    entries: dict[str, set[str]] = {}
    for match in re.finditer(r"wss://\S+/policy/([A-Za-z0-9_-]+)/\S+", text):
        url, name = match.group(0), match.group(1)
        SAFE.url(url)
        entries.setdefault(name, set()).add(url)
    return entries


def model_url(name):
    name = route(name)
    matches = load_models().get(name, set())
    if len(matches) != 1:
        raise TowerError("连接单中该路由不存在或对应多个不同 URL；请核对路由名。")
    return next(iter(matches))


def load_account():
    """Read 'email: ...' and 'password: ...' lines from the private account file, if present."""
    try:
        text = ACCOUNT.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return None
    except OSError:
        raise TowerError("无法读取 submission/TOWER_ACCOUNT_PRIVATE.txt。") from None
    fields = {}
    for line in text.splitlines():
        match = re.match(r"\s*(email|password)\s*[:=]\s*(.*?)\s*$", line, re.I)
        if match and not line.lstrip().startswith("#"):
            fields[match.group(1).lower()] = match.group(2)
    if not fields.get("email") or not fields.get("password"):
        raise TowerError("账号文件需要 'email: ...' 和 'password: ...' 两行。")
    SAFE.add(fields["password"])
    return fields["email"], fields["password"]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Client:
    def __init__(self, execute=False):
        self.execute = execute
        self.cookie = os.environ.get("TOWER_SESSION_COOKIE", "").strip()
        if "\r" in self.cookie or "\n" in self.cookie:
            raise TowerError("会话 Cookie 不可包含换行。")
        SAFE.add(self.cookie)
        for part in self.cookie.split(";"):
            if "=" in part:
                SAFE.add(part.split("=", 1)[1].strip())
        # The environment cookie wins; otherwise log in with the private account file.
        self.account = None if self.cookie else load_account()
        self.logged_in = False
        self.jar = http.cookiejar.CookieJar()
        self.csrf = ""
        self.me = None
        self.last_request = 0.0
        self.opener = None  # Offline previews need neither TLS initialization nor a network stack.

    def has_auth(self):
        return bool(self.cookie or self.account)

    def login(self):
        email, password = self.account
        try:
            self.send("/auth/login", "POST", {"email": email, "password": password})
        except TowerError as error:
            raise TowerError("登录失败（" + str(error) + "）。请核对账号文件；若官网对登录也要求人机验证，"
                             "改用浏览器 Cookie 方式（README）。") from None
        for cookie in self.jar:
            SAFE.add(cookie.value)
        self.logged_in = True

    def request(self, path, method="GET", body=None, headers=None, *, stream=False):
        if not self.has_auth():
            raise TowerError("没有登录凭证：请在 submission/TOWER_ACCOUNT_PRIVATE.txt 写入账号密码，或设置 TOWER_SESSION_COOKIE。")
        if not path.startswith("/") or path.startswith("//") or "#" in path or "\r" in path or "\n" in path:
            raise TowerError("拒绝不合法的 API 路径。")
        if stream and (method != "GET" or not path.startswith("/videos/")):
            raise TowerError("流式请求仅允许 GET 视频文件。")
        if method != "GET":
            if not self.execute or method != "POST" or not any(re.fullmatch(p, path) for p in MUTATIONS):
                raise TowerError("拒绝未授权的状态更改请求。")
            # A renewed session invalidates the cached identity and CSRF token.
            if self.account and self.logged_in and self.me is None:
                self.identity()
            if not self.csrf:
                raise TowerError("/me 未提供 CSRF token；拒绝写入。")
        if self.account and not self.logged_in:
            self.login()
        try:
            raw = self.send(path, method, body, headers, stream=stream)
        except SessionExpired:
            if method != "GET":
                raise TowerError("POST 遇到 HTTP 401；未重发、未续期。请先用 runs 核实是否已受理。") from None
            if not self.account:
                raise
            say("GET 会话过期；使用账号重新登录一次，再重试本次 GET。")
            self.logged_in = False
            self.me = None
            self.csrf = ""
            self.jar.clear()
            self.login()
            # Deliberately outside the handler: a second 401 stops immediately.
            raw = self.send(path, method, body, headers, stream=stream)
        if stream:
            return raw  # Caller owns the response context and must close it.
        try:
            result = json.loads(raw)
        except (ValueError, UnicodeError):
            raise TowerError("API 返回非 JSON 数据；已停止。") from None
        # Learn known sensitive values before any output of a successful response.
        self.learn(result)
        return result

    def send(self, path, method="GET", body=None, headers=None, *, stream=False):
        """One HTTP exchange; returns the raw body. Callers enforce which requests are allowed."""
        wait = 1.05 - (time.monotonic() - self.last_request)
        if wait > 0:
            time.sleep(wait)
        self.last_request = time.monotonic()
        hdr = {"Accept": "application/json", "Content-Type": "application/json",
               "Origin": ORIGIN, "Referer": ORIGIN + "/"}
        if self.cookie:
            hdr["Cookie"] = self.cookie
        if self.csrf:
            hdr["X-CSRF-Token"] = self.csrf
        hdr.update(headers or {})
        data = None if body is None else json.dumps(body, allow_nan=False).encode("utf-8")
        req = urllib.request.Request(BASE + path, data=data, headers=hdr, method=method)
        try:
            if self.opener is None:
                self.opener = urllib.request.build_opener(NoRedirect(), urllib.request.HTTPCookieProcessor(self.jar))
            response = self.opener.open(req, timeout=30)
            if stream:
                return response
            with response:
                raw = response.read(32 * 1024 * 1024 + 1)
                if len(raw) > 32 * 1024 * 1024:
                    raise TowerError("响应超过 32 MiB；已停止。")
                return raw
        except urllib.error.HTTPError as error:
            status = error.code
            if stream:
                error.close()
                if status == 401:
                    raise SessionExpired("HTTP 401：会话失效；已停止。") from None
                raise TowerError(f"HTTP {status}：视频下载停止，不跟随重定向或重试。") from None
            if status == 401:
                raise SessionExpired("HTTP 401：会话失效；已停止。") from None
            if status in (403, 429):
                raise TowerError(f"HTTP {status}：会话/权限/CSRF 或限流错误；已停止，不自动重试。") from None
            # Do not print raw transport objects, response headers, or request bodies.
            detail = ""
            if not 300 <= status < 400:
                try:
                    payload = json.loads(error.read(65536))
                    issue = payload.get("error", {}) if isinstance(payload, dict) else {}
                    if isinstance(issue, dict):
                        detail = SAFE.text(str(issue.get("code", "")) + ": " + str(issue.get("message", "")))
                except (ValueError, OSError):
                    pass
            raise TowerError(f"HTTP {status}；已停止，不跟随重定向或重试。 {detail}") from None
        except (urllib.error.URLError, OSError, TimeoutError):
            raise TowerError("网络请求失败/超时；未重试。若是提交请求，请先 runs 核实是否已受理。") from None

    def learn(self, value):
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, str) and re.search(r"(?i)(csrf|token|cookie|password|secret|authorization|api.?key)", key):
                    SAFE.add(item)
                if isinstance(item, str) and re.match(r"(?i)wss?://", item):
                    SAFE.url(item)
                self.learn(item)
        elif isinstance(value, list):
            for item in value:
                self.learn(item)

    def identity(self):
        if self.me is None:
            data = self.request("/me")
            if not isinstance(data, dict) or not data.get("team_id"):
                raise TowerError("/me 响应结构无法识别。")
            identifier(data["team_id"])
            self.csrf = data.get("csrf_token", "")
            if not isinstance(self.csrf, str) or "\r" in self.csrf or "\n" in self.csrf:
                raise TowerError("CSRF token 格式无法识别。")
            SAFE.add(self.csrf)
            self.me = data
        return self.me

    def mutate(self, path, body, headers=None):
        say({"mode": "EXECUTE" if self.execute else "DRY-RUN", "method": "POST",
             "path": "/api/v1" + path,
             "headers": {"Cookie": MASK, "X-CSRF-Token": MASK, **(headers or {})},
             "body": body})
        if self.execute:
            return self.request(path, "POST", body, headers)
        say("仅预览，未发送 POST。")
        return None


def endpoint_list(client):
    data = client.request("/endpoints")
    if not isinstance(data, list) or any(not isinstance(x, dict) or not x.get("endpoint_id") for x in data):
        raise TowerError("/endpoints 不是预期的 endpoint 数组。")
    return data


def select_endpoint(client, value):
    items = endpoint_list(client)
    matches = [x for x in items if x["endpoint_id"] == value]
    if not matches:
        matches = [x for x in items if x.get("display_name") == value]
    if len(matches) != 1:
        raise TowerError("endpoint 不存在或同名歧义；请用 endpoints 返回的唯一 ID。")
    endpoint = matches[0]
    identifier(endpoint["endpoint_id"])
    supported = endpoint.get("supported_variants")
    if supported is not None and (not isinstance(supported, list) or VARIANT not in supported):
        raise TowerError("endpoint 未登记支持 Task3-2。")
    return endpoint


def select_track(client):
    tracks = client.request("/tracks?include_all_control_rates=true")
    if not isinstance(tracks, list):
        raise TowerError("/tracks 不是预期数组。")
    found = []
    for t in tracks:
        if not isinstance(t, dict):
            raise TowerError("track 结构无法识别。")
        variants = t.get("variants")
        if (t.get("access") != "internal" and t.get("action_dt_s") == 0.1
                and isinstance(variants, list) and len(variants) == 1
                and isinstance(variants[0], dict) and variants[0].get("id") == VARIANT):
            found.append(t)
    if len(found) != 1 or not found[0].get("id") or not found[0].get("version"):
        raise TowerError("Task3-2 / 10 Hz 没有唯一可用公开 release；不会猜测 track/version。")
    if not isinstance(found[0]["id"], str) or not isinstance(found[0]["version"], str):
        raise TowerError("track id/version 类型无法识别。")
    return found[0]


def qualification(data, expected_id=None):
    if not isinstance(data, dict) or data.get("status") not in CHECK_STATES:
        raise TowerError("qualification 缺失或出现未知状态；已停止。")
    identifier(data.get("preflight_id"))
    if expected_id is not None and data["preflight_id"] != expected_id:
        raise TowerError("服务端返回了不同的 preflight ID；已停止。")
    return data["status"]


def check_binding(data, endpoint_id, body):
    for key, expected in {**body, "endpoint_id": endpoint_id}.items():
        if key in data and data[key] != expected:
            raise TowerError("qualification 与选定 endpoint/release 不匹配。")


def start_check(client, endpoint_id, body):
    response = client.mutate(f"/endpoints/{endpoint_id}/preflights", body)
    if not client.execute:
        return None
    if not isinstance(response, dict):
        raise TowerError("Check 响应结构无法识别；请在官网核实。")
    check_id = identifier(response.get("preflight_id"))
    if "status" in response:
        qualification(response, check_id)
    check_binding(response, endpoint_id, body)
    say({"preflight_id": check_id, "status": response.get("status", "queued")})
    if response.get("status") == "failed":
        say({"failure_details": response})
        raise TowerError("Qualification failed；失败详情已脱敏。")
    return response


def wait_interval(seconds, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TowerError("等待超时；只停止本地等待，不取消官网任务，也不重复提交。")
    time.sleep(min(seconds, remaining))
    if time.monotonic() >= deadline:
        raise TowerError("等待超时；只停止本地等待，不取消官网任务，也不重复提交。")


def wait_check(client, response, seconds, deadline, endpoint_id, body):
    check_id = response["preflight_id"]
    while response.get("status") != "passed":
        wait_interval(seconds, deadline)
        response = client.request("/preflights/" + check_id)
        state = qualification(response, check_id)
        check_binding(response, endpoint_id, body)
        say({"preflight_id": check_id, "status": state})
        if state == "failed":
            say({"failure_details": response})
            raise TowerError("Qualification failed；失败详情已脱敏。")


def run_list(client):
    payload = client.request("/submissions")
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise TowerError("/submissions 响应结构无法识别。")
    items = payload["items"]
    # The shipped client only consumes items; never mistake a truncated page for all team runs.
    for key in ("next", "next_cursor", "next_page", "has_more", "next_page_token", "continuation_token"):
        if payload.get(key):
            raise TowerError("服务端返回分页信息；前端未提供翻页协议，无法安全确认队列总数。")
    if payload.get("pagination"):
        raise TowerError("发现未确认的分页协议；已停止。")
    if isinstance(payload.get("total"), int) and payload["total"] != len(items):
        raise TowerError("返回的评测列表不完整；已停止。")
    ids = set()
    for item in items:
        if not isinstance(item, dict) or item.get("evaluation_status") not in RUN_STATES:
            raise TowerError("评测出现未知状态或结构；已停止。")
        ident = identifier(item.get("submission_id"))
        if ident in ids:
            raise TowerError("评测列表包含重复 ID；已停止。")
        ids.add(ident)
        episodes = item.get("episodes")
        if not isinstance(episodes, dict) or any(type(episodes.get(k)) is not int for k in ("resolved", "planned")):
            raise TowerError("episode 进度结构无法识别。")
        if not 0 <= episodes["resolved"] <= episodes["planned"]:
            raise TowerError("episode 计数不合法。")
    return items


def selected_run(items, run_id):
    identifier(run_id)
    found = [x for x in items if x["submission_id"] == run_id]
    if len(found) != 1:
        raise TowerError("当前队伍未找到该 run；请用完整 submission_id。")
    return found[0]


def capacity(items):
    count = sum(x["evaluation_status"] in ACTIVE for x in items)
    if count >= 6:
        raise TowerError("当前队伍已有至少 6 个 queued/running 评测；未提交。")
    return count


def idempotency_headers():
    key = os.environ.get("TOWER_IDEMPOTENCY_KEY") or secrets.token_hex(32)
    SAFE.add(key)
    if not re.fullmatch(r"[A-Za-z0-9_-]{16,128}", key):
        raise TowerError("TOWER_IDEMPOTENCY_KEY 应为 16–128 位字母、数字、下划线或连字符。")
    return {"Idempotency-Key": key}


def table(rows, columns):
    values = [[SAFE.text(row.get(key, "—")).replace("\n", " ") for key, _ in columns] for row in rows]
    labels = [label for _, label in columns]
    widths = [max([len(label)] + [len(row[i]) for row in values]) for i, label in enumerate(labels)]
    say("  ".join(label.ljust(widths[i]) for i, label in enumerate(labels)))
    for row in values:
        say("  ".join(value.ljust(widths[i]) for i, value in enumerate(row)))
    if not rows:
        say("（无记录）")


def task_summary(variants):
    """Keep the endpoints table one line per row: Task3-2 support plus a count of the rest."""
    if not isinstance(variants, list):
        return "—"
    head = "Task3-2" if VARIANT in variants else "no Task3-2"
    others = len(variants) - (VARIANT in variants)
    return head + (f" (+{others} other)" if others else "")


def show_runs(items):
    rows = [{**x, "progress": f'{x["episodes"]["resolved"]}/{x["episodes"]["planned"]}'} for x in items]
    table(rows, [("submission_id", "RUN"), ("model_name", "MODEL"),
                 ("evaluation_status", "STATUS"), ("progress", "EPISODES"), ("retry_allowed", "RETRY")])


def precheck(endpoint, model):
    entries = load_models()
    if model:
        url = model_url(model)
        if endpoint.get("url") != url:
            raise TowerError("--precheck 无法确认该模型路由与登记 endpoint URL 一致；未提交。")
    else:
        candidates = [name for name, urls in entries.items() if endpoint.get("url") in urls and len(urls) == 1]
        if len(candidates) != 1:
            raise TowerError("无法从 endpoint URL 唯一映射本地路由；使用 --model 并核对登记 URL。")
        model = candidates[0]
    if os.name != "nt":
        raise TowerError("--precheck 需要 Windows PowerShell。")
    # Capture both streams in memory; the existing checker can echo URLs in exceptions.
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-File",
             str(ROOT / "tools" / "check_task32_endpoint.ps1"), "-Model", route(model)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90, check=False,
            env={k: v for k, v in os.environ.items() if k not in {"TOWER_SESSION_COOKIE", "TOWER_IDEMPOTENCY_KEY"}},
            cwd=str(ROOT),
        )
    except (OSError, subprocess.TimeoutExpired):
        raise TowerError("本地 endpoint 预检未完成；未提交。") from None
    # Deliberately do not forward arbitrary subprocess output.
    if result.returncode:
        raise TowerError("本地 endpoint 预检失败（子进程输出已抑制以保护 URL）；未提交。")
    say(f"本地接口握手预检通过：{model}。这不是正式仿真成绩。")


def offline_preview(args, client):
    say("未设置会话：离线模板预览；ID、release、qualification、队列容量和 Retry 条件尚未验证。")
    if args.command == "save-endpoint":
        client.mutate("/teams/<team_id>/endpoints", {
            "display_name": args.name, "url": model_url(args.model), "supported_variants": [VARIANT]})
    elif args.command == "check":
        client.mutate("/endpoints/<endpoint_id>/preflights", {"track_id": "<Task3-2 at 10Hz>", "track_version": "<current release>"})
    elif args.command == "queue":
        client.mutate("/submissions", {"team_id": "<team_id>", "endpoint_id": "<endpoint_id>",
            "track_id": "<Task3-2 at 10Hz>", "track_version": "<current release>", "model_name": "<registered display_name>"},
            {"Idempotency-Key": MASK})
    else:
        client.mutate("/submissions/" + identifier(args.run) + "/retry", {"expected_retry_generation": "<current retry_generation>"})
    if getattr(args, "precheck", False):
        say("dry-run 不连接模型服务，不运行 --precheck。")


def export_result(result, run_id, path):
    if not isinstance(result, dict) or result.get("submission_id") != run_id or not isinstance(result.get("metrics"), dict):
        raise TowerError("结果 ID 或 metrics 结构无法识别；未导出。")
    m = result["metrics"]
    metrics = {"TSR": m.get("task_success_rate") if m.get("task_success_rate") is not None else m.get("success_rate"),
               "GSR": m.get("grasp_success_rate"), "PSR": m.get("place_success_rate"),
               "LHPR": m.get("long_horizon_progress_rate") if m.get("long_horizon_progress_rate") is not None else m.get("progress_rate"),
               "ODR": m.get("operation_disturbance_rate")}
    for value in metrics.values():
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
            raise TowerError("结果指标类型无法识别；未导出。")
    output = SAFE.clean({"source": "official_api", "submission_id": run_id,
        "metrics": metrics, "metric_units": "raw ratios; ODR is unscaled and may exceed 1",
        "coverage": result.get("coverage"),
        "episode_schema": "unverified; preserve all server fields in result, do not infer missing counts",
        "result": result})
    # Keep every server count/episode field, even when its schema is not consumed by the UI.
    encoded = json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path:
        target = Path(path).resolve()
        if target.suffix.lower() != ".json" or (ROOT / "submission").resolve() in target.parents or RAW_SITE.resolve() in target.parents:
            raise TowerError("结果只允许写入新的 .json 文件，不能写入 submission/ 或 raw_site/。")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("x", encoding="utf-8") as stream:
                stream.write(encoded)
        except OSError:
            raise TowerError("无法创建结果文件（可能已存在）；不会覆盖已有文件。") from None
        say("已保存完整脱敏响应；逐 episode 明细是否存在尚未验证。")
        say({"submission_id": run_id, "metrics": metrics, "coverage": result.get("coverage")})
    else:
        say(output)
    say("逐 episode 字段尚未经登录响应验证；缺失计数不会补零或推算。")
    return metrics


def utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_videos(payload):
    """Validate the statically observed schema; never invent episode numbering."""
    if not isinstance(payload, list):
        raise TowerError("视频列表不是预期数组。")
    names = {name: camera for camera, name in VIDEO_CAMERAS.items()}
    rows, seen, episodes = [], set(), {}
    for item in payload:
        if not isinstance(item, dict):
            raise TowerError("视频条目结构无法识别。")
        attempt, trial, variant = (item.get(k) for k in ("attempt_id", "trial_index", "variant"))
        # Live API (2026-10-15): one angle per panel, e.g. [180, 180, 0, 0] for the four-camera video.
        rotation = item.get("display_rotation_degrees")
        angles = rotation if isinstance(rotation, list) else [] if rotation is None else [rotation]
        size = item.get("bytes")
        if (not isinstance(attempt, str) or not attempt or len(attempt) > 512
                or type(trial) is not int or trial < 0
                or not isinstance(variant, str) or not variant
                or item.get("name") not in names
                or any(type(a) not in (int, float) or not math.isfinite(a) for a in angles)
                or (size is not None and (type(size) is not int or size < 0))):
            raise TowerError("视频字段或相机名称无法识别；已停止。")
        episode = (trial + 1, variant)
        if attempt in episodes and episodes[attempt] != episode:
            raise TowerError("同一 attempt 的 repeat/variant 不一致；已停止。")
        episodes[attempt] = episode
        camera = names[item["name"]]
        if (attempt, camera) in seen:
            raise TowerError("视频列表存在重复相机条目；已停止。")
        seen.add((attempt, camera))
        rows.append({"repeat": trial + 1, "attempt_id": attempt, "variant": variant,
                     "camera": camera, "filename": f"repeat{trial + 1:02d}_{camera}.mp4",
                     "display_rotation_degrees": rotation})
    return sorted(rows, key=lambda row: (row["repeat"], row["attempt_id"], row["camera"]))


def video_file_path(directory, name):
    path = directory / name
    if path.is_symlink() or path.resolve().parent != directory or (path.exists() and not path.is_file()):
        raise TowerError("视频输出路径不是目录内的普通文件；已停止。")
    return path


def video_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(VIDEO_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def download_video(client, row, directory):
    target = video_file_path(directory, row["filename"])
    part = video_file_path(directory, row["filename"] + ".part")
    offset = part.stat().st_size if part.exists() and not target.exists() else 0
    if offset > MAX_VIDEO_BYTES:
        raise TowerError("已有 .part 超过单文件 2 GiB 上限。")
    path = "/videos/" + urllib.parse.quote(row["attempt_id"], safe="") + "/" + urllib.parse.quote(
        VIDEO_CAMERAS[row["camera"]], safe="")
    headers = {"Accept": "video/*", "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with client.request(path, headers=headers, stream=True) as response:
        kind = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if not re.fullmatch(r"video/[a-z0-9.+_-]+", kind):
            raise TowerError("Content-Type 不是视频类；未写入响应内容。")
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise TowerError("视频响应使用未知内容编码；已停止。")
        length = response.headers.get("Content-Length")
        if length is not None:
            if not re.fullmatch(r"[0-9]+", length):
                raise TowerError("视频 Content-Length 无效。")
            length = int(length)
        status = response.status
        total = length
        if status == 206:
            match = re.fullmatch(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)", response.headers.get("Content-Range", ""))
            if not offset or not match:
                raise TowerError("视频 Range 响应无法验证；已停止。")
            start, end, total = map(int, match.groups())
            if start != offset or end != total - 1 or end < start or (length is not None and length != end - start + 1):
                raise TowerError("视频 Range 范围/长度不匹配；保留 .part。")
        elif status == 200:
            offset = 0  # Range ignored: restart this partial file, never append a full body.
        else:
            raise TowerError(f"HTTP {status}：视频响应状态无法识别；已停止。")
        if total is not None and total > MAX_VIDEO_BYTES:
            raise TowerError("视频超过单文件 2 GiB 上限；未下载。")
        if target.exists():
            if total is None or target.stat().st_size != total:
                raise TowerError("已有视频大小不同或无法确认；不会覆盖已有文件。")
            say(f"跳过 {target.name}：{total} 字节（大小一致）。")
            return {**row, "bytes": total, "sha256": video_hash(target)}
        size = offset
        say(f"下载 {target.name}：{size}/{total if total is not None else '未知'} 字节。")
        last_progress = time.monotonic()
        # xb protects a new partial from accidental clobbering; existing .part is resumable.
        mode = "ab" if offset else ("wb" if part.exists() else "xb")
        with part.open(mode) as output:
            while True:
                block = response.read(VIDEO_BLOCK)
                if not block:
                    break
                if size + len(block) > MAX_VIDEO_BYTES or (total is not None and size + len(block) > total):
                    raise TowerError("视频实际长度超过声明长度或 2 GiB 上限；保留 .part。")
                output.write(block)
                size += len(block)
                if time.monotonic() - last_progress >= 1:
                    say(f"下载 {target.name}：{size}/{total if total is not None else '未知'} 字节。")
                    last_progress = time.monotonic()
        if total is not None and size != total:
            raise TowerError("视频未收完整；保留 .part 供下次续传。")
    digest = video_hash(part)
    # Windows rename refuses an existing destination; POSIX needs link + unlink
    # for the same atomic, no-clobber publication semantics.
    if os.name == "nt":
        part.rename(target)
    else:
        os.link(part, target)
        part.unlink()
    say(f"完成 {target.name}：{size} 字节。")
    return {**row, "bytes": size, "sha256": digest}


def load_video_index(directory, run_id):
    path = video_file_path(directory, "index.json")
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data.get("source") != "official_api_videos" or data.get("submission_id") != run_id
                or not isinstance(data.get("files"), list)):
            raise ValueError
        records = {}
        fields = {"repeat", "attempt_id", "variant", "camera", "filename", "bytes", "sha256", "display_rotation_degrees"}
        for row in data["files"]:
            if not isinstance(row, dict) or set(row) != fields or type(row["repeat"]) is not int or row["repeat"] < 1:
                raise ValueError
            if row["camera"] not in VIDEO_CAMERAS or row["filename"] != f'repeat{row["repeat"]:02d}_{row["camera"]}.mp4':
                raise ValueError
            if row["filename"] in records:
                raise ValueError
            records[row["filename"]] = row
        return records
    except (ValueError, TypeError, AttributeError, KeyError):
        raise TowerError("已有 index.json 不是本命令的有效索引；不会覆盖。") from None


def save_video_index(directory, run_id, records):
    target = video_file_path(directory, "index.json")
    data = SAFE.clean({"source": "official_api_videos", "submission_id": run_id,
                       "files": sorted(records.values(), key=lambda row: row["filename"])})
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temp, target)  # Only the validated, tool-owned index is updated.
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


def videos(client, run_id, out_dir, camera="four", episodes=None, list_only=False, item=None):
    completed, total = 0, None
    try:
        identifier(run_id)
        client.identity()
        item = item if item is not None else selected_run(run_list(client), run_id)
        if item["evaluation_status"] not in {"evaluated", "failed"}:
            raise TowerError("视频只允许读取 evaluated 或 failed 的 run。")
        rows = parse_videos(client.request(f"/submissions/{run_id}/videos"))
        if episodes:
            if set(episodes) - {row["repeat"] for row in rows}:
                raise TowerError("指定 repeat 不在视频列表中；请先 --list 核对。")
            rows = [row for row in rows if row["repeat"] in episodes]
        if list_only:
            grouped = {}
            for row in rows:
                key = row["attempt_id"]
                grouped.setdefault(key, {**row, "attempt": key[:8], "cameras": []})["cameras"].append(row["camera"])
            table([{**row, "cameras": ", ".join(row["cameras"])} for row in grouped.values()],
                  [("repeat", "REPEAT"), ("attempt", "ATTEMPT"), ("variant", "VARIANT"), ("cameras", "CAMERAS")])
            return
        rows = [row for row in rows if camera == "all" or row["camera"] == camera]
        total = len(rows)
        if len({row["filename"] for row in rows}) != total:
            raise TowerError("多个 attempt/variant 对应同一目标文件名；请 --list 核对，未下载或覆盖。")
        root = submit_out_dir(out_dir)
        directory = root / run_id
        if directory.is_symlink() or directory.resolve().parent != root:
            raise TowerError("视频目录指向输出目录之外；已停止。")
        directory.mkdir(parents=True, exist_ok=True)
        records = load_video_index(directory, run_id)
        for row in rows:
            old = records.get(row["filename"])
            if old and any(old[key] != SAFE.clean(row[key]) for key in ("attempt_id", "variant", "repeat", "camera")):
                raise TowerError("已有索引的文件属于另一条 episode；不会覆盖或复用。")
        save_video_index(directory, run_id, records)
        if not rows:
            say("没有可下载的视频。")
        for row in rows:
            record = download_video(client, row, directory)
            records[row["filename"]] = record
            save_video_index(directory, run_id, records)
            completed += 1
    except (OSError, http.client.HTTPException):
        raise TowerError("视频传输或本地文件操作失败；已停止，保留已完成文件和 .part。") from None
    finally:
        if not list_only:
            remaining = total - completed if total is not None else "未知（尚未取得有效列表）"
            say(f"视频文件：已完成 {completed}，未完成 {remaining}（已完成含大小一致而跳过的文件）。")


def progress_line(path, state, episodes, metrics=None):
    # Only validated states, integer counts and numeric metrics enter the log.
    # Never append server diagnostics, retry_reason, names, URLs or request data.
    entry = {"time": utc_stamp(), "status": state, "progress": {
        "resolved": episodes["resolved"], "planned": episodes["planned"]}}
    if metrics is not None:
        entry["metrics"] = metrics
    line = SAFE.text(json.dumps(entry, ensure_ascii=False, allow_nan=False))
    say(line)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
    except OSError:
        raise TowerError("无法追加进度日志；只停止本地等待，官网任务未取消。") from None


def submit_out_dir(value):
    target = Path(value).resolve()
    for forbidden in ((ROOT / "submission").resolve(), RAW_SITE.resolve()):
        if target == forbidden or forbidden in target.parents:
            raise TowerError("结果及日志不能写入 submission/ 或 raw_site/。")
    if target.exists() and not target.is_dir():
        raise TowerError("--out-dir 必须为目录。")
    return target


def wait_submission(args, client, item, out_dir, deadline):
    run_id = identifier(item["submission_id"])
    log_path = out_dir / (run_id + ".log")
    # Prevent an existing symlink from redirecting an append outside out_dir.
    if log_path.resolve().parent != out_dir:
        raise TowerError("进度日志路径指向输出目录之外；已停止。")
    say(f"步骤 5：等待评测 {run_id}；进度追加到 {log_path}。")
    previous = None
    while True:
        state, episodes = item["evaluation_status"], item["episodes"]
        if state not in {"queued", "running", "evaluated", "failed"}:
            raise TowerError("该评测状态尚未确认含义；已停止，请用 runs 核实。")
        current = (state, episodes["resolved"], episodes["planned"])
        if current != previous:
            progress_line(log_path, state, episodes)
            previous = current
        if state == "failed":
            say("步骤 7：评测失败，查看重试资格与进度。")
            say({"retry_allowed": item.get("retry_allowed"), "retry_reason": item.get("retry_reason"),
                 "episodes": episodes})
            say(f"可用 tower retry --run {run_id} --execute 手动申请；本命令不会自动 Retry。")
            raise TowerError("评测 failed；已停止。")
        if state == "evaluated":
            say("步骤 6：拉取并导出正式结果，显示 TSR/GSR/PSR/LHPR/ODR。")
            result = client.request(f"/submissions/{run_id}/results")
            name = item.get("model_name")
            if not isinstance(name, str) or not name:
                raise TowerError("run 缺少 model_name；无法命名结果文件。")
            name = re.sub(r"[^\w.-]+", "_", SAFE.text(name))[:100].strip(". ") or "model"
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            target = out_dir / f"{name}_{run_id[:8]}_{stamp}.json"
            metrics = export_result(result, run_id, target)
            progress_line(log_path, state, episodes, metrics)
            say(f"结果文件：{target}")
            if args.videos:
                videos(client, run_id, out_dir / "videos", camera=args.videos, item=item)
            return
        try:
            wait_interval(args.watch_interval, deadline)
        except TowerError:
            progress_line(log_path, "timeout", episodes)
            say(f"可用 tower submit --resume {run_id} --execute 继续等待。")
            raise
        item = selected_run(run_list(client), run_id)


def submit(args, client, me):
    deadline = time.monotonic() + args.timeout_hours * 3600
    out_dir = submit_out_dir(args.out_dir)
    if args.resume:
        say("步骤 5：读取指定 run，恢复本地等待。")
        item = selected_run(run_list(client), args.resume)
        if not client.execute:
            show_runs([item])
            say("DRY-RUN：已读取一次状态；加 --execute 才轮询并导出，不会重新提交。")
            return
        return wait_submission(args, client, item, out_dir, deadline)

    say("步骤 1：选择 endpoint 和唯一 Task3-2 / 10 Hz track。")
    endpoint = select_endpoint(client, args.endpoint)
    track = select_track(client)
    eid = endpoint["endpoint_id"]
    body = {"track_id": track["id"], "track_version": track["version"]}
    name = endpoint.get("display_name")
    if not isinstance(name, str) or not name:
        raise TowerError("endpoint 缺少 model_name 对应的 display_name。")
    latest_path = f"/endpoints/{eid}/preflights/latest?" + urllib.parse.urlencode(body)
    say("步骤 2：读取该 endpoint 与当前 track id/version 的 latest preflight。")
    latest = client.request(latest_path)
    # These empty forms are supported by the static client; HTTP errors and
    # nonempty unknown shapes remain fatal until the user verifies the API.
    state = None
    if latest is not None and latest != {}:
        state = qualification(latest)
        check_binding(latest, eid, body)
    if state == "passed":
        say("Qualification 已 passed，跳过 Check。")
    else:
        say("步骤 2：发起 Check；执行模式下等待 passed / failed。")
        response = start_check(client, eid, body)
        if client.execute:
            wait_check(client, response, args.check_interval, deadline, eid, body)

    say("步骤 3：检查最新 qualification 与全队 queued/running 容量。")
    if client.execute:
        latest = client.request(latest_path)
        if qualification(latest) != "passed":
            raise TowerError("最新 qualification 尚未 passed；未排队。")
        check_binding(latest, eid, body)
    elif state != "passed":
        say("DRY-RUN：qualification 尚未 passed；下方排队请求仅在 Check 通过后才可执行。")
    items = run_list(client)
    count = capacity(items)
    say(f"当前 queued/running = {count}/6。")
    if args.precheck:
        if client.execute:
            say("步骤 3：运行本地握手预检。")
            precheck(endpoint, args.model)
            latest = client.request(latest_path)
            if qualification(latest) != "passed":
                raise TowerError("预检后 qualification 不再 passed；未排队。")
            check_binding(latest, eid, body)
            items = run_list(client)
            capacity(items)
        else:
            say("dry-run 不连接模型服务，不运行 --precheck。")
    before = {x["submission_id"] for x in items}
    headers = idempotency_headers()
    if client.execute and time.monotonic() >= deadline:
        raise TowerError("本地等待时限已到；未排队。")
    say("步骤 4：发送一次排队请求，并通过 runs 列表差集确认本次 run。" if client.execute
        else "步骤 4：预览通过资格检查后将发送的排队请求。")
    client.mutate("/submissions", {"team_id": me["team_id"], "endpoint_id": eid,
                  **body, "model_name": name}, headers)
    if not client.execute:
        say("DRY-RUN 完成：未发起 Check 或排队，不轮询。")
        return
    try:
        found = [x for x in run_list(client) if x["submission_id"] not in before and x.get("model_name") == name]
    except TowerError:
        raise TowerError("排队 POST 已发送，但无法核实新 run。请先用 runs 核实；绝不自动再次 POST。") from None
    if len(found) != 1:
        raise TowerError("排队 POST 已发送，但新 run 未找到或不唯一。请先用 runs 核实，再用 submit --resume；绝不自动再次 POST。")
    say({"submission_id": found[0]["submission_id"]})
    wait_submission(args, client, found[0], out_dir, deadline)


def dispatch(args, client):
    mutating = args.command in {"save-endpoint", "check", "queue", "retry"}
    if mutating and not client.has_auth() and not client.execute:
        offline_preview(args, client)
        return
    if args.command == "videos":
        return videos(client, args.run, args.out_dir, args.camera, args.episode, args.list)
    if args.command == "submit":
        say("准备：读取当前队伍会话。")
    me = client.identity()
    if args.command == "submit":
        submit(args, client, me)
    elif args.command == "whoami":
        say({k: me.get(k) for k in ("team_id", "team_name", "email")})
    elif args.command == "endpoints":
        rows = [{**x, "tasks": task_summary(x.get("supported_variants"))} for x in endpoint_list(client)]
        table(rows, [("endpoint_id", "ID"), ("display_name", "NAME"), ("tasks", "TASKS")])
    elif args.command == "save-endpoint":
        # No update endpoint was observed: this command creates a new record only.
        name = args.name.strip()
        if not 1 <= len(name) <= 128:
            raise TowerError("显示名长度必须为 1–128。")
        if any(x.get("display_name") == name for x in endpoint_list(client)):
            raise TowerError("已有同名 endpoint；不会重复登记。请用其 ID 或选择不同名称。")
        body = {"display_name": name, "url": model_url(args.model), "supported_variants": [VARIANT]}
        response = client.mutate(f'/teams/{me["team_id"]}/endpoints', body)
        if response is not None:
            if not isinstance(response, dict) or not response.get("endpoint_id"):
                raise TowerError("登记响应结构未知；请先 endpoints 核实，勿盲目重复提交。")
            say({"endpoint_id": response["endpoint_id"], "display_name": response.get("display_name")})
    elif args.command in {"check", "queue"}:
        endpoint = select_endpoint(client, args.endpoint)
        track = select_track(client)
        body = {"track_id": track["id"], "track_version": track["version"]}
        eid = endpoint["endpoint_id"]
        if args.command == "check":
            response = start_check(client, eid, body)
            if response is None:
                return
            if args.wait:
                wait_check(client, response, args.interval, time.monotonic() + args.timeout, eid, body)
        else:
            latest = client.request(f"/endpoints/{eid}/preflights/latest?" + urllib.parse.urlencode(body))
            if qualification(latest) != "passed":
                raise TowerError("该 endpoint 在所选 Task3-2 / 10 Hz release 尚未 qualification passed。")
            check_binding(latest, eid, body)
            count = capacity(run_list(client))
            say(f"排队前检查通过：qualification passed；当前 queued/running = {count}/6。")
            if args.precheck:
                if client.execute:
                    precheck(endpoint, args.model)
                    capacity(run_list(client))
                else:
                    say("dry-run 不连接模型服务，不运行 --precheck。")
            name = endpoint.get("display_name")
            if not isinstance(name, str) or not name:
                raise TowerError("endpoint 缺少 model_name 对应的 display_name。")
            response = client.mutate("/submissions", {"team_id": me["team_id"], "endpoint_id": eid,
                **body, "model_name": name}, idempotency_headers())
            if response is not None:
                if not isinstance(response, dict) or not response.get("submission_id"):
                    raise TowerError("排队响应结构未知；请先 runs 核实，勿盲目重复提交。")
                if "evaluation_status" in response and response["evaluation_status"] not in RUN_STATES:
                    raise TowerError("提交返回未知状态；请用 runs 核实。")
                say(response)
    elif args.command == "runs":
        show_runs(run_list(client))
    elif args.command == "retry":
        items = run_list(client)
        item = selected_run(items, args.run)
        if item["evaluation_status"] != "failed" or item.get("retry_allowed") is not True:
            say({"status": item["evaluation_status"], "retry_reason": item.get("retry_reason")})
            raise TowerError("该评测不满足官网 Retry 条件；未提交。")
        if item["episodes"]["planned"] <= item["episodes"]["resolved"]:
            raise TowerError("没有未完成 episode；不会重跑已评分的不成功 episode。")
        capacity(items)
        generation = item.get("retry_generation", 0)
        if type(generation) is not int or generation < 0:
            raise TowerError("retry_generation 无法识别。")
        response = client.mutate(f'/submissions/{identifier(args.run)}/retry', {"expected_retry_generation": generation})
        if response is not None:
            if not isinstance(response, dict):
                raise TowerError("Retry 响应结构未知；请先 runs 核实。")
            for key in ("evaluation_status", "status"):
                if key in response and response[key] not in RUN_STATES:
                    raise TowerError("Retry 返回未知状态；请先 runs 核实。")
            say(response)
    elif args.command == "result":
        item = selected_run(run_list(client), args.run)
        if item["evaluation_status"] != "evaluated":
            raise TowerError("该评测尚未 evaluated；请先 runs/watch。")
        export_result(client.request(f'/submissions/{identifier(args.run)}/results'), args.run, args.json)
    elif args.command == "watch":
        while True:
            items = run_list(client)
            show_runs(items)
            if not any(x["evaluation_status"] in ACTIVE for x in items):
                say("当前没有 queued/running 评测；failed/unfinished 仍需人工检查。")
                return
            time.sleep(args.interval)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes invalid values, potentially including a pasted credential.
        self.print_usage(sys.stderr)
        self.exit(2, "参数无效；请用 --help。不要通过命令行参数传凭证或模型 URL。\n")


def interval(value):
    number = float(value)
    if not math.isfinite(number) or number < 15:
        raise argparse.ArgumentTypeError("轮询间隔不能低于 15 秒")
    return number


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("必须为正数")
    return number


def repeat_number(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("repeat 编号从 1 开始")
    return number


def parser():
    p = Parser(description="TOWER Task3-2 / 10 Hz 自动提交；写操作默认 dry-run。Python 标准库，无第三方依赖。")
    sub = p.add_subparsers(dest="command", required=True)
    for name, help_text in [("whoami", "验证运行时会话，显示当前队伍"), ("endpoints", "列出已登记 endpoint（不显示 URL）"),
                            ("runs", "列出队伍全部评测和 episode 进度")]:
        sub.add_parser(name, help=help_text)
    save = sub.add_parser("save-endpoint", help="从私有连接单读取路由并登记（默认 dry-run）")
    save.add_argument("--model", required=True, help="连接单中的路由名，例如 act / pi05-a15k")
    save.add_argument("--name", required=True, help="官网显示名")
    for name in ("check", "queue"):
        cmd = sub.add_parser(name, help="资格检查" if name == "check" else "排队评测")
        cmd.add_argument("--endpoint", required=True, help="endpoint ID 或精确显示名")
        cmd.add_argument("--task", choices=["Task3-2"], default="Task3-2")
        cmd.add_argument("--rate", type=int, choices=[10], default=10)
        cmd.add_argument("--execute", action="store_true", help="实际发送写请求；否则只预览")
        if name == "check":
            cmd.add_argument("--wait", action="store_true", help="执行后轮询到 passed/failed")
            cmd.add_argument("--interval", type=interval, default=15, help="轮询秒数，最小 15")
            cmd.add_argument("--timeout", type=positive, default=3600, help="等待秒数，默认 3600")
        else:
            cmd.add_argument("--precheck", action="store_true", help="执行前调用现有 PS1 握手检查")
            cmd.add_argument("--model", help="预检路由名；必须与登记 URL 完全一致")
    save.add_argument("--execute", action="store_true")
    retry = sub.add_parser("retry", help="仅重试官网允许重试的失败 episode")
    retry.add_argument("--run", required=True, help="完整 submission_id")
    retry.add_argument("--execute", action="store_true")
    result = sub.add_parser("result", help="读取脱敏结果，保留每条 episode 服务端原始计数")
    result.add_argument("--run", required=True)
    result.add_argument("--json", metavar="OUT.json", help="写入新 JSON；拒绝覆盖已有文件")
    video = sub.add_parser("videos", help="列出或下载官网 episode 视频（只读）")
    video.add_argument("--run", required=True, help="完整 submission_id")
    video.add_argument("--list", action="store_true", help="只列出 episode 和可用相机，不下载")
    video.add_argument("--camera", choices=[*VIDEO_CAMERAS, "all"], default="four")
    video.add_argument("--episode", type=repeat_number, action="append", help="网页 repeat 编号（从 1 开始），可多次指定")
    video.add_argument("--out-dir", default="official_results/videos")
    watch = sub.add_parser("watch", help="轮询至没有 queued/running 评测")
    watch.add_argument("--interval", type=interval, default=60, help="轮询秒数，默认 60，最小 15")
    pipeline = sub.add_parser("submit", help="一键 Check → 排队 → 等评测 → 拉结果（默认 dry-run）")
    source = pipeline.add_mutually_exclusive_group(required=True)
    source.add_argument("--endpoint", help="endpoint ID 或精确显示名")
    source.add_argument("--resume", metavar="SUBMISSION_ID", help="恢复等待，不重新 Check 或排队")
    pipeline.add_argument("--model", help="预检路由名；必须与登记 URL 完全一致")
    pipeline.add_argument("--precheck", action="store_true", help="排队前运行现有本地握手检查")
    pipeline.add_argument("--execute", action="store_true", help="实际提交并等待；resume 时只等待和导出")
    pipeline.add_argument("--check-interval", type=interval, default=15, help="资格轮询秒数，最小 15")
    pipeline.add_argument("--watch-interval", type=interval, default=60, help="评测轮询秒数，默认 60，最小 15")
    pipeline.add_argument("--timeout-hours", type=positive, default=12, help="本次流程的本地等待时限，默认 12 小时")
    pipeline.add_argument("--out-dir", default="official_results", help="结果和进度日志目录")
    pipeline.add_argument("--videos", choices=["four", "all"], help="导出结果后下载视频到 <out-dir>/videos；默认不下载")
    return p


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        args = parser().parse_args(argv)
        if getattr(args, "model", None):
            route(args.model)
        if args.command == "save-endpoint" and not 1 <= len(args.name.strip()) <= 128:
            raise TowerError("显示名长度必须为 1–128。")
        client = Client(execute=getattr(args, "execute", False))
        dispatch(args, client)
        return 0
    except TowerError as error:
        say("错误：" + str(error))
        return 1
    except KeyboardInterrupt:
        say("已停止等待；未取消官网任务。")
        return 130
    except Exception:
        # Avoid tracebacks containing secret URLs/headers or untrusted response objects.
        say("错误：未预期的本地错误；已停止，未重试。请先 runs 核实任何已发送请求。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
