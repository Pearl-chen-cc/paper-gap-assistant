"""Automated tests for Paper Research-Gap Mining Workbench (MVP)."""

import base64
import hashlib
import http.client
import io
import importlib.util
import json
import os
import socket
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_server_module():
    """Load workbench-server.py dynamically (filename contains a hyphen)."""
    spec = importlib.util.spec_from_file_location(
        "workbench_server", REPO_ROOT / "workbench-server.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


srv = load_server_module()


class TestWorkbenchValidation(unittest.TestCase):
    """Unit tests for URL SSRF checks, prompt building, and LLM output schema checks."""

    def test_api_base_validation(self):
        public_addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        loopback_addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))]
        private_addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443))]

        with patch.object(srv.socket, "getaddrinfo", return_value=public_addr):
            self.assertEqual(srv.api_base("https://api.example.com/v1/"), "https://api.example.com/v1")
            self.assertEqual(srv.api_base("https://api.example.com:443/v1"), "https://api.example.com:443/v1")

        for bad in (
            "http://api.example.com/v1",
            "https://user:pass@api.example.com/v1",
            "https://api.example.com/v1?x=1",
            "https://api.example.com:8443/v1",
        ):
            with patch.object(srv.socket, "getaddrinfo", return_value=public_addr):
                with self.assertRaises(ValueError):
                    srv.api_base(bad)

        for internal in (loopback_addr, private_addr):
            with patch.object(srv.socket, "getaddrinfo", return_value=internal):
                with self.assertRaises(ValueError):
                    srv.api_base("https://internal.example.com/v1")

    def test_topic_messages_validation(self):
        evidence = [
            {"id": "E1", "title": "Paper A", "page": 1, "text": "Early-career workers show mixed effects."},
            {"id": "E2", "title": "User Note", "page": None, "text": "Need wage dataset check."},
        ]
        messages, allowed = srv.topic_messages({
            "mode": "explore",
            "question": "生成式 AI 与早期职业劳动者就业变化",
            "data_conditions": "",
            "evidence": evidence,
        })
        self.assertEqual(len(messages), 2)
        self.assertEqual(allowed, {"E1", "E2"})

        messages_v, allowed_v = srv.topic_messages({
            "mode": "verify",
            "question": "生成式 AI 是否降低初级岗位招聘",
            "data_conditions": "只有已发表论文",
            "evidence": [evidence[0]],
        })
        self.assertEqual(len(messages_v), 2)
        self.assertEqual(allowed_v, {"E1"})

        invalid_payloads = [
            {"mode": "other", "question": "q", "data_conditions": "", "evidence": [evidence[0]]},
            {"mode": "explore", "question": "   ", "data_conditions": "", "evidence": [evidence[0]]},
            {"mode": "explore", "question": "q", "data_conditions": "", "evidence": []},
            {"mode": "explore", "question": "q", "data_conditions": "", "evidence": [{"id": "X1", "title": "A", "page": 1, "text": "t"}]},
            {"mode": "explore", "question": "q", "data_conditions": "", "evidence": [evidence[0], evidence[0]]},
        ]
        for bad in invalid_payloads:
            with self.assertRaises(ValueError):
                srv.topic_messages(bad)

    def test_validate_topics(self):
        allowed = {"E1", "E2"}
        valid_obj = {
            "coverage": [{"statement": "已覆盖任务效率观察", "evidence_ids": ["E1"]}],
            "gaps": [{
                "angle": "长期工资追踪",
                "reason": "样本仅覆盖短期",
                "literature_type": "实证面板研究",
                "keywords_zh": "生成式AI 工资 面板",
                "keywords_en": "generative AI wages panel",
                "evidence_ids": ["E1"],
            }],
            "primary": {
                "title": "主选题",
                "question": "研究问题",
                "method": "对比分析",
                "data": "已有文献摘录",
                "boundary": "仅限所选材料",
                "next": "核对第1页指标",
                "evidence_ids": ["E1"],
            },
            "backup": None,
        }
        parsed = srv.validate_topics(json.dumps(valid_obj, ensure_ascii=False), allowed)
        self.assertEqual(parsed["primary"]["title"], "主选题")
        self.assertIsNone(parsed["backup"])

        fenced = f"```json\n{json.dumps(valid_obj, ensure_ascii=False)}\n```"
        parsed_fenced = srv.validate_topics(fenced, allowed)
        self.assertEqual(parsed_fenced["coverage"][0]["evidence_ids"], ["E1"])

        # Evidence-insufficient downgrade: both primary and backup are None
        downgraded = dict(valid_obj, primary=None, backup=None)
        parsed_down = srv.validate_topics(json.dumps(downgraded, ensure_ascii=False), allowed)
        self.assertIsNone(parsed_down["primary"])

        # Out-of-scope evidence ID must fail
        out_of_scope = json.loads(json.dumps(valid_obj))
        out_of_scope["primary"]["evidence_ids"] = ["E99"]
        with self.assertRaises(ValueError):
            srv.validate_topics(json.dumps(out_of_scope), allowed)

        # Backup without primary or duplicate title must fail
        backup_only = json.loads(json.dumps(valid_obj))
        backup_only["backup"] = dict(valid_obj["primary"], title="主选题")
        with self.assertRaises(ValueError):
            srv.validate_topics(json.dumps(backup_only), allowed)
        backup_no_primary = json.loads(json.dumps(valid_obj))
        backup_no_primary["primary"] = None
        backup_no_primary["backup"] = dict(valid_obj["primary"], title="备选")
        with self.assertRaises(ValueError):
            srv.validate_topics(json.dumps(backup_no_primary), allowed)


    def test_reviewed_evidence_preserves_multiple_pages_and_checks_comparisons(self):
        evidence = [
            {"id": "E1", "paper_id": "p1", "title": "A", "page": 2, "text": "Wage data", "kind": "方法与数据"},
            {"id": "E2", "paper_id": "p1", "title": "A", "page": 8, "text": "Wage changes", "kind": "结果与结论"},
            {"id": "E3", "paper_id": "p2", "title": "B", "page": 5, "text": "Occupational exposure", "kind": "结果与结论"},
        ]
        messages, allowed = srv.topic_messages({
            "mode": "explore", "question": "Question", "data_conditions": "",
            "evidence_reviewed": True, "evidence": evidence,
        })
        self.assertEqual(json.loads(messages[1]["content"])["evidence"], evidence)
        result = {
            "coverage": [{"statement": "Wages", "evidence_ids": ["E1", "E2"]}],
            "gaps": [{"angle": "Joint measurement", "reason": "Measures differ",
                      "literature_type": "Panel", "keywords_zh": "工资", "keywords_en": "wage exposure",
                      "evidence_ids": ["E2", "E3"]}],
            "outcome": "需补证", "outcome_reason": "Measures differ",
            "comparison": [{"comparability": "部分可比", "statement": "Different measures", "evidence_ids": ["E2", "E3"]}],
            "primary": None, "backup": None,
        }
        papers = {entry["id"]: entry["paper_id"] for entry in evidence}
        self.assertIsNone(srv.validate_topics(json.dumps(result), allowed, papers)["primary"])
        result["comparison"][0]["evidence_ids"] = ["E1", "E2"]
        with self.assertRaisesRegex(ValueError, "不同论文"):
            srv.validate_topics(json.dumps(result), allowed, papers)

    def test_reviewed_conclusions_and_optional_gaps(self):
        single = {"coverage": [{"statement": "Unverified note", "evidence_ids": ["E1"]}],
                  "comparison": [], "gaps": [], "primary": None, "backup": None,
                  "outcome": "本轮未发现足够依据", "outcome_reason": "Only a reading note"}
        self.assertEqual(srv.validate_topics(json.dumps(single), {"E1"}, {"E1": "p1"})["gaps"], [])
        single["outcome"] = "需补证"
        with self.assertRaisesRegex(ValueError, "不一致"):
            srv.validate_topics(json.dumps(single), {"E1"}, {"E1": "p1"})
        comparable = dict(single, outcome="可提出候选选题", outcome_reason="Same measure, conflicting results",
                          comparison=[{"statement": "Opposite results for the same outcome",
                                       "comparability": "可比较", "evidence_ids": ["E1", "E2"]}],
                          primary={"title": "Why do results differ", "question": "Question", "method": "Compare",
                                   "data": "Wage panel", "boundary": "Two samples", "next": "Compare samples",
                                   "feasibility": "Current data permits checking definitions only",
                                   "evidence_ids": ["E1", "E2"]})
        result = srv.validate_topics(json.dumps(comparable), {"E1", "E2"}, {"E1": "p1", "E2": "p2"})
        self.assertIn("definitions", result["primary"]["feasibility"])



class TestStaticAssets(unittest.TestCase):
    """Verify required static assets and subpath deployment patches."""

    def test_static_assets_present_and_patched(self):
        mvp_html = (REPO_ROOT / "release-demo" / "index.html").read_text(encoding="utf-8")
        self.assertIn("new URL('api/ai/'", mvp_html)
        self.assertNotIn("http://127.0.0.1:18767", mvp_html)

        prototype = REPO_ROOT / "prototype" / "index.html"
        if not prototype.exists():
            prototype = REPO_ROOT.parent / "05-原型" / "index.html"
        proto_html = prototype.read_text(encoding="utf-8")
        self.assertIn("results.dataset.stale='true'", proto_html)
        self.assertIn("selectAllFixtures", proto_html)
        self.assertIn("data-delete", proto_html)

        pdf_bytes = (REPO_ROOT / "samples" / "fictional-english-study.pdf").read_bytes()
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))


class TestHTTPServer(unittest.TestCase):
    """Integration tests against the live HTTP Handler on an ephemeral local port."""

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), srv.Handler)
        cls.port = cls.server.server_port
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def _request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, raw
        finally:
            conn.close()

    def test_http_server_endpoints_and_origin_guard(self):
        status, html = self._request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("Paper", html)

        allowed_origin = f"http://127.0.0.1:{self.port}"
        with patch.dict(os.environ, {"PAPER_ALLOWED_ORIGINS": allowed_origin}):
            status, body = self._request("POST", "/api/ai/unknown", body=b"{}")
            self.assertEqual(status, 404)

            status, body = self._request(
                "POST",
                "/api/ai/check",
                body=b"{}",
                headers={"Origin": "https://evil.example", "Content-Type": "application/json"},
            )
            self.assertEqual(status, 403)

            # Unauthenticated /api/ai/check without key returns 400; /api/user/api-config still requires login (401)
            status, body = self._request(
                "POST",
                "/api/ai/check",
                body=b"{}",
                headers={"Origin": allowed_origin, "Content-Type": "application/json"},
            )
            self.assertEqual(status, 400)
            self.assertIn("API Key", json.loads(body)["error"])

            status, body = self._request(
                "POST", "/api/user/api-config", body=b"{}",
                headers={"Origin": allowed_origin, "Authorization": "Bearer fixture-key"},
            )
            self.assertEqual(status, 401)
            self.assertIn("登录", json.loads(body)["error"])

            with patch.object(srv.storage, "user_for", return_value={"id": 1}):
                status, body = self._request(
                    "POST", "/api/ai/check", body=b'{"base_url":"http://127.0.0.1"}',
                    headers={"Origin": allowed_origin, "Authorization": "Bearer fixture-key"},
                )
                self.assertEqual(status, 400)
                self.assertIn("HTTPS", json.loads(body)["error"])

    def test_zero_login_and_zero_key_ai_grading_flow(self):
        origin = f"http://127.0.0.1:{self.port}"
        headers = {"Origin": origin, "Content-Type": "application/json"}
        reviewed_payload = json.dumps({
            "mode": "explore",
            "question": "生成式 AI 与早期职业劳动者就业变化",
            "data_conditions": "仅有已发表论文",
            "evidence_reviewed": True,
            "evidence": [
                {"id": "E1", "paper_id": "p1", "kind": "结果与结论", "title": "Paper A", "page": 1, "text": "Task speed rose 18%."},
                {"id": "E2", "paper_id": "p2", "kind": "方法与数据", "title": "Paper B", "page": 2, "text": "Wages were not tracked."},
            ],
        })
        with patch.dict(os.environ, {"PAPER_ALLOWED_ORIGINS": origin, "PAPER_DEFAULT_API_KEY": ""}):
            # 1. Builtin zero-key topics with 2 papers
            status, raw = self._request("POST", "/api/ai/topics", reviewed_payload, headers)
            self.assertEqual(status, 200)
            data = json.loads(raw)
            self.assertEqual(data["ai_mode"], "builtin_fallback")
            self.assertEqual(data["outcome"], "可提出候选选题")
            self.assertIsNotNone(data["primary"])
            self.assertEqual(len(data["comparison"]), 1)

            # 2. Builtin zero-key read & gaps
            status, raw = self._request(
                "POST", "/api/ai/read",
                json.dumps({"question": "主要结论是什么？", "excerpt": "Task speed rose 18%."}), headers,
            )
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(raw)["ai_mode"], "builtin_fallback")

            status, raw = self._request(
                "POST", "/api/ai/gaps",
                json.dumps({"question": "AI 就业", "excerpt": "Task speed rose 18%."}), headers,
            )
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(raw)["ai_mode"], "builtin_fallback")

        # 3. Server-default LLM key used when set, and gracefully falls back to builtin if upstream fails
        with patch.dict(os.environ, {
            "PAPER_ALLOWED_ORIGINS": origin,
            "PAPER_DEFAULT_API_KEY": "sk-server-default-test",
            "PAPER_DEFAULT_BASE_URL": "https://api.example.test/v1",
            "PAPER_DEFAULT_MODEL": "default-model",
        }), patch.object(srv, "api_base", return_value="https://api.example.test/v1"):
            llm_reply = io.BytesIO(json.dumps({"choices": [{"message": {"content": "服务端默认模型回答"}}]}).encode())
            with patch.object(srv.opener, "open", return_value=llm_reply) as upstream:
                status, raw = self._request(
                    "POST", "/api/ai/read",
                    json.dumps({"question": "总结", "excerpt": "Sample excerpt"}), headers,
                )
                self.assertEqual(status, 200)
                parsed = json.loads(raw)
                self.assertEqual(parsed["ai_mode"], "server_default")
                self.assertEqual(parsed["answer"], "服务端默认模型回答")
                self.assertEqual(upstream.call_args.args[0].get_header("Authorization"), "Bearer sk-server-default-test")

            with patch.object(srv.opener, "open", side_effect=srv.URLError("quota")):
                status, raw = self._request("POST", "/api/ai/topics", reviewed_payload, headers)
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(raw)["ai_mode"], "builtin_fallback")

    @patch.object(srv.storage, "user_for", return_value={"id": 1})
    def test_topic_upstream_error_feedback(self, _user_for):
        headers = {"Origin": f"http://127.0.0.1:{self.port}", "Authorization": "Bearer fixture-key"}
        body = json.dumps({
            "base_url": "https://api.example.test/v1", "model": "test-model",
            "mode": "explore", "question": "Research question", "data_conditions": "",
            "evidence": [{"id": "E1", "title": "Fixture", "page": 1, "text": "Sample evidence"}],
        })
        path = "/api/ai/topics"
        with patch.object(srv, "api_base", return_value="https://api.example.test/v1"):
            with patch.object(srv.opener, "open", side_effect=srv.URLError(TimeoutError())) as upstream:
                status, response = self._request("POST", path, body, headers)
                self.assertEqual(status, 504)
                self.assertIn("超时", json.loads(response)["error"])
                self.assertEqual(upstream.call_args.kwargs["timeout"], 70)
            with patch.object(srv.opener, "open", side_effect=srv.URLError("offline")):
                status, response = self._request("POST", path, body, headers)
                self.assertEqual(status, 502)
                self.assertIn("无法连接", json.loads(response)["error"])
            with patch.object(srv.opener, "open", return_value=io.BytesIO(b"<html>wrong endpoint</html>")):
                status, response = self._request("POST", path, body, headers)
                self.assertEqual(status, 502)
                self.assertIn("JSON", json.loads(response)["error"])

    @patch.object(srv.storage, "user_for", return_value={"id": 1})
    def test_topic_retries_invalid_reference(self, _user_for):
        origin = f"http://127.0.0.1:{self.port}"
        payload = {
            "base_url": "https://api.example.test/v1", "model": "DeepSeek-V4.1-Flash",
            "mode": "explore", "question": "Question", "data_conditions": "",
            "evidence": [{"id": "E1", "title": "Fixture", "page": 1, "text": "Sample evidence"}],
        }
        gap = {"angle": "angle", "reason": "reason", "literature_type": "type",
               "keywords_zh": "中文", "keywords_en": "English", "evidence_ids": ["E1"]}

        def upstream_response(reference):
            answer = {"coverage": [{"statement": "coverage", "evidence_ids": [reference]}],
                      "gaps": [gap], "primary": None, "backup": None}
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]}).encode())

        with patch.object(srv, "api_base", return_value=payload["base_url"]), patch.object(
                srv.opener, "open", side_effect=[upstream_response("E99"), upstream_response("E1")]) as upstream:
            status, body = self._request("POST", "/api/ai/topics", json.dumps(payload),
                                         {"Origin": origin, "Authorization": "Bearer fixture-key"})
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["coverage"][0]["evidence_ids"], ["E1"])
            self.assertEqual(upstream.call_count, 2)
            self.assertIn("E1", json.loads(upstream.call_args.args[0].data)["messages"][-1]["content"])

    def test_translation_relay(self):
        origin = f"http://127.0.0.1:{self.port}"
        headers = {"Origin": origin, "Content-Type": "application/json"}
        path = "/paper/api/translate"
        with patch.dict(os.environ, {"PAPER_ALLOWED_ORIGINS": origin}):
            self.assertEqual(self._request("POST", path, b'{"text":""}', headers)[0], 400)
            self.assertEqual(self._request("POST", path, b'{"text":"Sample"}',
                                          dict(headers, Origin="https://different.example"))[0], 403)
            with patch.object(srv.opener, "open", return_value=io.BytesIO(
                json.dumps({"translatedText": "样本"}).encode()
            )) as upstream:
                status, body = self._request("POST", path, b'{"text":"Sample"}', headers)
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body)["translatedText"], "样本")
                request = upstream.call_args.args[0]
                self.assertEqual(request.full_url, "http://127.0.0.1:15000/translate")
                self.assertEqual(json.loads(request.data)["q"], "Sample")
            with patch.object(srv.opener, "open", side_effect=OSError):
                self.assertEqual(self._request("POST", path, b'{"text":"Sample"}', headers)[0], 503)


class TestAccountPersistence(unittest.TestCase):
    @contextmanager
    def running_server(self):
        srv.storage.setup()
        with ThreadingHTTPServer(("127.0.0.1", 0), srv.Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield server.server_port
            finally:
                server.shutdown()
                thread.join()

    def request(self, port, method, path, data=None, cookie=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        headers.setdefault("Origin", f"http://127.0.0.1:{port}")
        if cookie:
            headers["Cookie"] = cookie
        if data is not None:
            headers["Content-Type"] = "application/json"
        try:
            conn.request(method, "/paper/api/" + path,
                         json.dumps(data).encode() if data is not None else None, headers)
            response = conn.getresponse()
            body = response.read()
            if response.getheader("Content-Type", "").startswith("application/json"):
                body = json.loads(body)
            return response.status, body, response.getheader("Set-Cookie")
        finally:
            conn.close()

    def test_accounts_keys_and_pdf_survive_restart(self):
        account = {"email": "reader@example.test", "password": "test-password"}
        key = "test-only-credential"
        base = "https://api.example.test/v1"
        pdf = (REPO_ROOT / "samples/fictional-english-study.pdf").read_bytes()
        identifier = hashlib.sha256(pdf).hexdigest()
        upload = {"paper": {"id": None, "title": "Fixture", "kind": "pdf", "pages": []},
                  "pdf": base64.b64encode(pdf).decode()}
        with tempfile.TemporaryDirectory() as directory, patch.object(srv.storage, "DATA", Path(directory)):
            with patch.dict(os.environ):
                os.environ.pop("PAPER_SECRET_KEY", None)
                os.environ.pop("PAPER_ALLOWED_ORIGINS", None)
                with self.running_server() as port:
                    self.assertEqual(self.request(port, "GET", "study")[0], 401)
                    self.assertEqual(self.request(port, "GET", "user/api-config")[0], 401)
                    status, _, header = self.request(port, "POST", "auth/register", account)
                    self.assertEqual(status, 200)
                    for attribute in ("HttpOnly", "Path=/", "SameSite=Lax"):
                        self.assertIn(attribute, header)
                    self.assertNotIn("Secure", header)
                    cookie = header.split(";", 1)[0]
                    routes = [{"title": "Research", "ids": [], "notes": [], "research": {"review": {"text": "Progress"}}}]
                    self.assertEqual(self.request(port, "POST", "study/routes",
                                                  {"revision": 0, "routes": routes}, cookie)[1], {"revision": 1})
                    self.assertEqual(self.request(port, "POST", "study/routes",
                                                  {"revision": 0, "routes": []}, cookie)[0], 409)
                    attachment = {"name": "progress.md", "data": base64.b64encode(b"Evidence").decode()}
                    doc_id = self.request(port, "POST", "study/documents", attachment, cookie)[1]["id"]
                    with patch.object(srv, "api_base", return_value=base):
                        status, body, _ = self.request(port, "POST", "user/api-config",
                            {"api_key": key, "base_url": base, "model": "test-model"}, cookie)
                    self.assertEqual(status, 200)
                    self.assertTrue(body["user"]["has_key"])
                    self.assertNotIn(key, json.dumps(body))
                    self.assertEqual(self.request(port, "POST", "library/upload", upload, cookie)[1]["id"], identifier)
                    self.assertTrue(self.request(port, "POST", "library/upload", upload, cookie)[1]["duplicate"])
                    self.assertEqual(self.request(port, "POST", "library/upload", upload)[0], 401)
                    self.assertEqual(self.request(port, "POST", "library/paper", {"paper": {}}, None)[0], 401)
                    state = {"id": identifier, "title": "Fixture", "kind": "pdf", "pages": [],
                             "read": True, "note": "Reading note",
                             "marks": [{"page": 1, "start": 0, "end": 5, "kind": "highlight"}],
                             "annotations": [{"page": 1, "text": "Study", "comment": "Method", "dimension": "方法"}]}
                    self.assertEqual(self.request(port, "POST", "library/paper", {"paper": state}, cookie)[0], 200)
                    self.assertEqual(self.request(port, "POST", "library/profile", {"interests": "Methods"}, cookie)[0], 200)
                    with srv.storage.database() as db:
                        user = db.execute("SELECT * FROM users").fetchone()
                        self.assertNotEqual(user["password"], account["password"].encode())
                        self.assertNotIn(key.encode(), user["api_key"])
                        self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
                key_file = Path(directory) / "api-encryption.key"
                original_key = key_file.read_bytes()
                self.assertEqual(key_file.stat().st_mode & 0o777, 0o600)
                with self.running_server() as port:
                    self.assertEqual(key_file.read_bytes(), original_key)
                    self.assertEqual(self.request(port, "GET", "auth/me", cookie=cookie)[1]["user"]["email"], account["email"])
                    self.assertEqual(self.request(port, "GET", "library/pdf/" + identifier, cookie=cookie)[1], pdf)
                    self.assertEqual(self.request(port, "GET", "study", cookie=cookie)[1]["routes"], routes)
                    self.assertEqual(self.request(port, "GET", "study/documents/" + doc_id, cookie=cookie)[1], attachment)
                    library = self.request(port, "GET", "library", cookie=cookie)[1]
                    self.assertEqual(library["interests"], "Methods")
                    for field in ("read", "note", "marks", "annotations"):
                        self.assertEqual(library["papers"][0][field], state[field])
                    with patch.object(srv, "api_base", return_value=base), patch.object(
                        srv.opener, "open", return_value=io.BytesIO(b'{"data":[{"id":"test-model"}]}')
                    ) as upstream:
                        self.assertEqual(self.request(port, "POST", "ai/check", {}, cookie)[0], 200)
                        self.assertEqual(upstream.call_args.args[0].get_header("Authorization"), "Bearer " + key)
                    other = dict(account, email="other@example.test")
                    _, _, other_header = self.request(port, "POST", "auth/register", other)
                    other_cookie = other_header.split(";", 1)[0]
                    self.assertEqual(self.request(port, "GET", "study", cookie=other_cookie)[1]["documents"], [])
                    self.assertEqual(self.request(port, "GET", "study/documents/" + doc_id, cookie=other_cookie)[0], 404)
                    self.assertEqual(self.request(port, "GET", "library", cookie=other_cookie)[1],
                                     {"papers": [], "interests": ""})
                    self.assertFalse(self.request(port, "GET", "user/api-config", cookie=other_cookie)[1]["user"]["has_key"])
                    self.assertEqual(self.request(port, "GET", "library/pdf/" + identifier, cookie=other_cookie)[0], 404)
                    self.assertEqual(self.request(port, "DELETE", "user/api-config", cookie=cookie)[0], 200)
                    self.assertEqual(self.request(port, "POST", "ai/check", {}, cookie)[0], 400)
                    self.assertEqual(self.request(port, "POST", "auth/logout", {}, cookie)[0], 200)
                    self.assertIsNone(self.request(port, "GET", "auth/me", cookie=cookie)[1]["user"])
                    status, _, header = self.request(port, "POST", "auth/login", account,
                        **{"X-Forwarded-Proto": "https"})
                    self.assertEqual(status, 200)
                    self.assertIn("Secure", header)
                    relogin_cookie = header.split(";", 1)[0]

                    # Delete study document endpoint
                    self.assertEqual(self.request(port, "DELETE", "study/documents/" + doc_id, cookie=relogin_cookie)[0], 200)
                    self.assertEqual(self.request(port, "GET", "study/documents/" + doc_id, cookie=relogin_cookie)[0], 404)

                    # One-click demo account login with 3 pre-seeded real PDFs and auto-bound encrypted key
                    with patch.dict(os.environ, {
                        "PAPER_DEFAULT_API_KEY": "sk-demo-test-12345",
                        "PAPER_DEFAULT_BASE_URL": "https://www.autodl.art/api/v1",
                        "PAPER_DEFAULT_MODEL": "DeepSeek-V4.1-Flash-1017",
                    }):
                        status, demo_data, demo_header = self.request(port, "POST", "auth/demo", {})
                        self.assertEqual(status, 200)
                        self.assertEqual(demo_data["email"], "demo@paper.local")
                        demo_cookie = demo_header.split(";", 1)[0]
                        demo_me = self.request(port, "GET", "auth/me", cookie=demo_cookie)[1]["user"]
                        self.assertTrue(demo_me["has_key"])
                        self.assertEqual(demo_me["base_url"], "https://www.autodl.art/api/v1")
                        self.assertEqual(demo_me["model"], "DeepSeek-V4.1-Flash-1017")
                        self.assertEqual(demo_me["api_key_mask"], "********")
                        self.assertEqual(self.request(port, "DELETE", "user/api-config", cookie=demo_cookie)[0], 403)
                        with patch.object(srv, "api_base", return_value="https://www.autodl.art/api/v1"), patch.object(
                            srv.opener, "open", return_value=io.BytesIO(b'{"data":[{"id":"DeepSeek-V4.1-Flash-1017"}]}')
                        ) as demo_upstream:
                            st_check, check_body, _ = self.request(
                                port, "POST", "ai/check", {"base_url": "https://www.autodl.art/api/v1"}, demo_cookie
                            )
                            self.assertEqual(st_check, 200)
                            self.assertIn("DeepSeek-V4.1-Flash-1017", check_body["models"])
                            self.assertEqual(demo_upstream.call_args.args[0].get_header("Authorization"), "Bearer sk-demo-test-12345")
                    demo_lib = self.request(port, "GET", "library", cookie=demo_cookie)[1]
                    self.assertEqual(len(demo_lib["papers"]), 3)
                    first_pdf = self.request(port, "GET", "library/pdf/" + demo_lib["papers"][0]["id"], cookie=demo_cookie)[1]
                    self.assertTrue(first_pdf.startswith(b"%PDF-"))

                    # Proxy X-Real-IP rate-limit isolation
                    for _ in range(30):
                        st, _, _ = self.request(port, "POST", "auth/login",
                                                {"email": account["email"], "password": "WrongPassword!"},
                                                **{"X-Real-IP": "203.0.113.10"})
                        self.assertEqual(st, 401)
                    st_locked, _, _ = self.request(port, "POST", "auth/login", account, **{"X-Real-IP": "203.0.113.10"})
                    self.assertEqual(st_locked, 429)
                    st_other, _, _ = self.request(port, "POST", "auth/login", account, **{"X-Real-IP": "203.0.113.11"})
                    self.assertEqual(st_other, 200)


if __name__ == "__main__":
    unittest.main()
