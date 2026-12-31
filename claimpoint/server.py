"""Small self-hosted workbench; input frames and results are isolated by audit owner."""
from __future__ import annotations

import copy
import csv
import hashlib
import hmac
import io
import json
import os
import secrets
import threading
import time
from datetime import datetime, timezone
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .engine import AuditData, audit, parse_csv, recompute_history, replay_values, render_report
from .llm import ModelClient, ask, load_env

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).parent / "static"


class ConflictError(ValueError):
    pass


class AuditStore:
    def __init__(self, limit=40, ttl=7200):
        self.items = {}
        self.lock = threading.RLock()
        self.limit, self.ttl = limit, ttl

    def _clean(self):
        now = time.time()
        expired = [k for k, v in self.items.items() if now - v["created"] > self.ttl]
        for key in expired:
            del self.items[key]

    def create(self, owner, data):
        result = audit(data)
        key = secrets.token_urlsafe(18)
        with self.lock:
            self._clean()
            if len(self.items) >= self.limit:
                raise ValueError("当前审计会话已满，请稍后重试；已有记录不会被静默覆盖")
            result.update(audit_id=key, version=1, created_at=datetime.now(timezone.utc).isoformat(), changes=[])
            result["report_md"] = render_report(result) + f"\n审计编号：{key}；版本：1\n"
            self.items[key] = dict(owner=owner, created=time.time(), revisions=[(data, result)])
        return copy.deepcopy(result)

    def get(self, owner, key, version=None):
        with self.lock:
            self._clean()
            item = self.items.get(key)
            if not item or item["owner"] != owner:
                raise KeyError("审计不存在、已过期或无权访问")
            revisions = item["revisions"]
            v = len(revisions) if version is None else int(version)
            if v < 1 or v > len(revisions):
                raise KeyError("审计版本不存在")
            data, result = revisions[v - 1]
            return data, copy.deepcopy(result)

    def supplement(self, owner, key, expected_version, dictionary=None, logs=None):
        with self.lock:
            old, previous = self.get(owner, key)
            if int(expected_version) != previous["version"]:
                raise ConflictError("审计已更新，请刷新后再补证")
            if dictionary is None and logs is None:
                raise ValueError("请选择至少一份补证文件")
            if len(self.items[key]["revisions"]) >= 20:
                raise ValueError("一个审计最多保留 20 个版本，请创建新审计")
            data = AuditData(table=old.table, features=old.features.copy(), id_col=old.id_col, time_col=old.time_col,
                             label=old.label, title=old.title,
                             dictionary=dictionary if dictionary is not None else old.dictionary,
                             logs=logs if logs is not None else old.logs)
            result = audit(data)
            before = {f["name"]: f["verdict"] for f in previous["fields"]}
            changes = [dict(field=f["name"], before=before[f["name"]], after=f["verdict"]) for f in result["fields"] if before[f["name"]] != f["verdict"]]
            result.update(audit_id=key, version=previous["version"] + 1, created_at=datetime.now(timezone.utc).isoformat(), changes=changes)
            result["report_md"] = render_report(result) + f"\n审计编号：{key}；版本：{result['version']}\n"
            self.items[key]["revisions"].append((data, result))
            return copy.deepcopy(result)

    def history(self, owner, key):
        with self.lock:
            self.get(owner, key)
            return [dict(version=r["version"], summary=r["summary"], created_at=r["created_at"], changes=r["changes"], input_sha256=r["input_sha256"])
                    for _, r in self.items[key]["revisions"]]


def data_from_payload(payload):
    table = parse_csv(payload.get("csv", ""))
    options = payload.get("mapping") or {}
    if not isinstance(options, dict):
        raise ValueError("列映射必须为对象")
    features = options.get("features") or []
    if not isinstance(features, list) or not all(isinstance(c, str) for c in features):
        raise ValueError("特征映射必须为列名列表")
    label = options.get("label")
    return AuditData(table=table, features=features, id_col=options.get("id_col") or "claim_id",
                     time_col=options.get("time_col") or "report_time", label=label or None,
                     dictionary=parse_csv(payload["dictionary_csv"]) if payload.get("dictionary_csv") else None,
                     logs=parse_csv(payload["log_csv"], max_rows=200000) if payload.get("log_csv") else None,
                     title=str(payload.get("filename") or "上传数据")[:120])


def password_record(password):
    salt = secrets.token_bytes(16)
    return salt, hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1)


class Application:
    def __init__(self, *, passwords=None, model_client=None):
        self.store = AuditStore()
        self.tokens = {}
        self.auth_lock = threading.RLock()
        self.started = time.time()
        self.model_client = model_client or ModelClient()
        if passwords is None:
            passwords = {"judge": os.getenv("CP_JUDGE_PASSWORD") or secrets.token_urlsafe(12),
                         "demo": os.getenv("CP_DEMO_PASSWORD") or secrets.token_urlsafe(12)}
            runtime = ROOT / "runtime"
            runtime.mkdir(exist_ok=True)
            # Local access sheet is deliberately excluded from all export archives.
            (runtime / "access.txt").write_text("仅保存在本机，请按赛事要求单独提供账号。\n" +
                                               "\n".join(f"{u}: {p}" for u, p in passwords.items()), encoding="utf-8")
        self.accounts = {name: password_record(pw) for name, pw in passwords.items()}

    def login(self, user, password):
        if not isinstance(user, str) or not isinstance(password, str) or len(password) > 1000:
            return None
        with self.auth_lock:
            now = time.time()
            self.tokens = {k: v for k, v in self.tokens.items() if v["exp"] > now}
            if len(self.tokens) >= 200:
                return None
        record = self.accounts.get(user)
        if record is None:
            # Keep password work comparable for unknown account names.
            record = (b"0" * 16, b"0" * 64)
        candidate = hashlib.scrypt(password.encode(), salt=record[0], n=16384, r=8, p=1)
        if not hmac.compare_digest(candidate, record[1]):
            return None
        token = secrets.token_urlsafe(32)
        with self.auth_lock:
            self.tokens[token] = dict(user=user, exp=time.time() + 7200)
        return token

    def handler(self):
        app = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "ClaimPoint/2.0"

            def log_message(self, fmt, *args):
                # Avoid logging query strings, CSVs, questions or tokens.
                return

            def send(self, status, value, ctype="application/json; charset=utf-8", headers=None):
                body = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'")
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def user(self):
                cookies = SimpleCookie()
                try:
                    cookies.load(self.headers.get("Cookie", ""))
                except Exception:
                    return None
                token = cookies.get("cp_token")
                with app.auth_lock:
                    rec = app.tokens.get(token.value) if token else None
                    return rec["user"] if rec and rec["exp"] > time.time() else None

            def payload(self):
                origin = self.headers.get("Origin")
                if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                    raise ValueError("不接受跨来源请求")
                if not self.headers.get("Content-Type", "").startswith("application/json"):
                    raise ValueError("请求需要 JSON 格式")
                size = int(self.headers.get("Content-Length", "0"))
                if size < 1 or size > 32 * 1024 * 1024:
                    raise ValueError("请求体不能为空或超过 32 MB")
                value = json.loads(self.rfile.read(size))
                if not isinstance(value, dict):
                    raise ValueError("请求必须为 JSON 对象")
                return value

            def do_GET(self):
                try:
                    self.get()
                except (ValueError, KeyError) as exc:
                    self.send(404 if isinstance(exc, KeyError) else 400, dict(ok=False, error=str(exc)))
                except Exception:
                    self.send(500, dict(ok=False, error="读取失败；请检查本地服务状态"))

            def get(self):
                url = urlsplit(self.path)
                params = parse_qs(url.query)
                if url.path in {"/", "/app", "/static/app.js", "/static/style.css"}:
                    name = "index.html" if url.path in {"/", "/app"} else url.path.rsplit("/", 1)[1]
                    ctype = {"index.html": "text/html; charset=utf-8", "app.js": "text/javascript; charset=utf-8", "style.css": "text/css; charset=utf-8"}[name]
                    return self.send(200, (STATIC / name).read_bytes(), ctype)
                if url.path == "/api/health":
                    return self.send(200, dict(ok=True, version="2.0.0"))
                user = self.user()
                if not user:
                    return self.send(401, dict(ok=False, error="请先登录"))
                if url.path == "/api/me":
                    return self.send(200, dict(user=user, model=app.model_client.status()))
                if url.path == "/api/cases":
                    from .scenarios import demo_catalog
                    return self.send(200, demo_catalog())
                if url.path == "/api/template":
                    allowed = {"table.csv", "dictionary.csv", "value_log.csv", "history.csv"}
                    name = params.get("name", [""])[0]
                    if name not in allowed:
                        raise ValueError("模板不存在")
                    return self.send(200, (ROOT / "examples" / name).read_bytes(), "text/csv; charset=utf-8")
                if url.path in {"/api/audit", "/api/history", "/api/report"}:
                    key = params.get("id", [""])[0]
                    version = params.get("version", [None])[0]
                    data, result = app.store.get(user, key, version)
                    if url.path == "/api/history":
                        return self.send(200, app.store.history(user, key))
                    if url.path == "/api/report":
                        return self.send(200, result["report_md"].encode(), "text/markdown; charset=utf-8")
                    return self.send(200, result)
                self.send(404, dict(ok=False, error="页面不存在"))

            def do_POST(self):
                try:
                    self.post()
                except ConflictError as exc:
                    self.send(409, dict(ok=False, error=str(exc)))
                except KeyError:
                    self.send(404, dict(ok=False, error="审计不存在、已过期或无权访问"))
                except (ValueError, TypeError) as exc:
                    self.send(400, dict(ok=False, error=str(exc)))
                except Exception:
                    self.send(500, dict(ok=False, error="操作失败，未改变已保存的审计版本"))

            def post(self):
                path = urlsplit(self.path).path
                body = self.payload()
                if path == "/api/login":
                    token = app.login(body.get("user", ""), body.get("password", body.get("pass", "")))
                    if not token:
                        return self.send(401, dict(ok=False, error="账号或密码不正确"))
                    secure = "; Secure" if os.getenv("CP_COOKIE_SECURE", "false").lower() == "true" else ""
                    return self.send(200, dict(ok=True), headers={"Set-Cookie": f"cp_token={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age=7200{secure}"})
                user = self.user()
                if not user:
                    return self.send(401, dict(ok=False, error="请先登录"))
                if path == "/api/logout":
                    cookies = SimpleCookie(self.headers.get("Cookie", ""))
                    with app.auth_lock:
                        if cookies.get("cp_token"):
                            app.tokens.pop(cookies["cp_token"].value, None)
                    return self.send(200, dict(ok=True), headers={"Set-Cookie": "cp_token=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0"})
                if path == "/api/upload":
                    return self.send(200, app.store.create(user, data_from_payload(body)))
                if path == "/api/case":
                    from .scenarios import demo_data
                    return self.send(200, app.store.create(user, demo_data(body.get("key"))))
                key = body.get("audit_id", "")
                if path == "/api/evidence":
                    dictionary = parse_csv(body["dictionary_csv"]) if body.get("dictionary_csv") else None
                    logs = parse_csv(body["log_csv"], max_rows=200000) if body.get("log_csv") else None
                    return self.send(200, app.store.supplement(user, key, body.get("expected_version"), dictionary, logs))
                data, result = app.store.get(user, key, body.get("version"))
                if path == "/api/ask":
                    client = app.model_client if body.get("use_model") is True else ModelClient(base_url="", api_key="", model="")
                    response = ask(result, body.get("question", ""), data.dictionary.to_dict("records") if data.dictionary is not None else [], client)
                    return self.send(200, dict(response, audit_id=key, version=result["version"]))
                if path == "/api/repair":
                    action = body.get("action")
                    if action == "drop":
                        bad = [f["name"] for f in result["fields"] if f["verdict"] == "polluted"]
                        repaired = data.table.drop(columns=bad)
                        note = "仅移除了确认污染字段；未验证字段仍待补证，不表示整体已通过。"
                    elif action == "replay":
                        repaired = replay_values(data)
                        note = "按日志选择决策时已可用的最近值；缺证或冲突处留空，不补造数据。"
                    elif action == "history":
                        history = parse_csv(body.get("history_csv", ""))
                        repaired = recompute_history(data.table, history, id_col=data.id_col, time_col=data.time_col,
                                                     entity_col=body.get("entity_col") or "entity_id")
                        note = "历史统计仅纳入当时已发生且标签已可用的其他案件；无历史时均值留空。"
                    else:
                        raise ValueError("整改动作仅支持 drop、replay、history")
                    return self.send(200, dict(csv=repaired.to_csv(index=False), note=note,
                                               metrics=None, metrics_note="本次文件整改不自动推断性能收益；性能实验请运行复现实验入口。"))
                self.send(404, dict(ok=False, error="接口不存在"))

        return Handler


def main():
    load_env()
    app = Application()
    host = os.getenv("CP_HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8765"))
    print(f"ClaimPoint v2: http://{host}:{port}")
    print("本机登录信息：runtime/access.txt；模型状态：" + app.model_client.status()["note"])
    ThreadingHTTPServer((host, port), app.handler()).serve_forever()
