#!/usr/bin/env python3
"""TOWER submission CLI. Python >=3.10, standard library only.

All mutations are dry-run unless --execute is supplied. Auth comes from the
account file the user keeps in submission/TOWER_ACCOUNT_PRIVATE.txt (login with
email + password, session kept in memory only) or from TOWER_SESSION_COOKIE.
No registration/captcha handling, automatic HTTP retries, or remote-code execution.
See submission_automation_20261015/API_NOTES.md for the static evidence.
"""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import math
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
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
MUTATIONS = (
    r"/teams/[A-Za-z0-9_-]+/endpoints",
    r"/endpoints/[A-Za-z0-9_-]+/preflights",
    r"/submissions",
    r"/submissions/[A-Za-z0-9_-]+/retry",
)


class TowerError(Exception):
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

    def request(self, path, method="GET", body=None, headers=None):
        if not self.has_auth():
            raise TowerError("没有登录凭证：请在 submission/TOWER_ACCOUNT_PRIVATE.txt 写入账号密码，或设置 TOWER_SESSION_COOKIE。")
        if not path.startswith("/") or path.startswith("//") or "#" in path or "\r" in path or "\n" in path:
            raise TowerError("拒绝不合法的 API 路径。")
        if method != "GET":
            if not self.execute or method != "POST" or not any(re.fullmatch(p, path) for p in MUTATIONS):
                raise TowerError("拒绝未授权的状态更改请求。")
            if not self.csrf:
                raise TowerError("/me 未提供 CSRF token；拒绝写入。")
        if self.account and not self.logged_in:
            self.login()
        raw = self.send(path, method, body, headers)
        try:
            result = json.loads(raw)
        except (ValueError, UnicodeError):
            raise TowerError("API 返回非 JSON 数据；已停止。") from None
        # Learn known sensitive values before any output of a successful response.
        self.learn(result)
        return result

    def send(self, path, method="GET", body=None, headers=None):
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
            with self.opener.open(req, timeout=30) as response:
                raw = response.read(32 * 1024 * 1024 + 1)
                if len(raw) > 32 * 1024 * 1024:
                    raise TowerError("响应超过 32 MiB；已停止。")
                return raw
        except urllib.error.HTTPError as error:
            status = error.code
            if status in (401, 403, 429):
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


def dispatch(args, client):
    mutating = args.command in {"save-endpoint", "check", "queue", "retry"}
    if mutating and not client.has_auth() and not client.execute:
        offline_preview(args, client)
        return
    me = client.identity()
    if args.command == "whoami":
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
            response = client.mutate(f"/endpoints/{eid}/preflights", body)
            if response is None:
                return
            if not isinstance(response, dict):
                raise TowerError("Check 响应结构无法识别；请在官网核实。")
            check_id = identifier(response.get("preflight_id"))
            if "status" in response:
                qualification(response, check_id)
            say({"preflight_id": check_id, "status": response.get("status", "queued")})
            if response.get("status") == "failed":
                say({"failure_details": response})
                raise TowerError("Qualification failed；失败详情已脱敏。")
            if args.wait:
                deadline = time.monotonic() + args.timeout
                while True:
                    data = client.request("/preflights/" + check_id)
                    state = qualification(data, check_id)
                    say({"preflight_id": check_id, "status": state})
                    if state == "failed":
                        say({"failure_details": data})
                        raise TowerError("Qualification failed；失败详情已脱敏。")
                    if state == "passed":
                        return
                    if time.monotonic() + args.interval > deadline:
                        raise TowerError("等待资格检查超时；不会取消或重复发起检查。")
                    time.sleep(args.interval)
        else:
            latest = client.request(f"/endpoints/{eid}/preflights/latest?" + urllib.parse.urlencode(body))
            if qualification(latest) != "passed":
                raise TowerError("该 endpoint 在所选 Task3-2 / 10 Hz release 尚未 qualification passed。")
            for key, expected in {**body, "endpoint_id": eid}.items():
                if key in latest and latest[key] != expected:
                    raise TowerError("qualification 与选定 endpoint/release 不匹配。")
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
            key = os.environ.get("TOWER_IDEMPOTENCY_KEY") or secrets.token_hex(32)
            SAFE.add(key)
            if not re.fullmatch(r"[A-Za-z0-9_-]{16,128}", key):
                raise TowerError("TOWER_IDEMPOTENCY_KEY 应为 16–128 位字母、数字、下划线或连字符。")
            response = client.mutate("/submissions", {"team_id": me["team_id"], "endpoint_id": eid,
                **body, "model_name": name}, {"Idempotency-Key": key})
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
    watch = sub.add_parser("watch", help="轮询至没有 queued/running 评测")
    watch.add_argument("--interval", type=interval, default=60, help="轮询秒数，默认 60，最小 15")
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
