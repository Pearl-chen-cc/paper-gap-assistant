"""Automated tests for Paper Research-Gap Mining Workbench (MVP)."""

import atexit
import base64
import http.client
import importlib.util
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from http.cookies import SimpleCookie
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_TMP_DATA_DIR = tempfile.TemporaryDirectory(prefix="paper-test-data-")
atexit.register(_TMP_DATA_DIR.cleanup)
os.environ["PAPER_DATA_DIR"] = _TMP_DATA_DIR.name


def load_server_module():
    """Load workbench-server.py dynamically (filename contains a hyphen)."""
    spec = importlib.util.spec_from_file_location(
        "workbench_server", REPO_ROOT / "workbench-server.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


srv = load_server_module()
srv.storage.setup()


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

        reviewed_evidence = [
            {
                "id": "E1",
                "title": "Paper A",
                "page": 1,
                "text": "Early-career workers show mixed effects.",
                "paper_id": "p1",
                "kind": "结果与结论",
            },
            {
                "id": "E2",
                "title": "User Note",
                "page": None,
                "text": "Need wage dataset check.",
                "paper_id": "p2",
                "kind": "阅读笔记",
            },
        ]
        messages_r, allowed_r = srv.topic_messages({
            "mode": "verify",
            "question": "生成式 AI 是否降低初级岗位招聘",
            "data_conditions": "只有已发表论文",
            "evidence_reviewed": True,
            "evidence": reviewed_evidence,
        })
        self.assertEqual(len(messages_r), 2)
        self.assertEqual(allowed_r, {"E1", "E2"})
        self.assertIn("comparability", messages_r[0]["content"])
        self.assertIn("feasibility", messages_r[0]["content"])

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
        allowed = {"E1", "E2", "E3"}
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

        downgraded = dict(valid_obj, primary=None, backup=None)
        parsed_down = srv.validate_topics(json.dumps(downgraded, ensure_ascii=False), allowed)
        self.assertIsNone(parsed_down["primary"])

        out_of_scope = json.loads(json.dumps(valid_obj))
        out_of_scope["primary"]["evidence_ids"] = ["E99"]
        with self.assertRaises(ValueError):
            srv.validate_topics(json.dumps(out_of_scope), allowed)

        # MVP-14 reviewed mode: outcome, comparability, feasibility, cross-paper check
        paper_map = {"E1": "p1", "E2": "p1", "E3": "p2"}
        reviewed_primary = dict(valid_obj["primary"], feasibility="手头已有公开摘录可先做口径核对")
        reviewed_valid = dict(
            valid_obj,
            outcome="可提出候选选题",
            outcome_reason="两篇论文分别覆盖就业与工资，可界定清晰比较口径",
            comparison=[{
                "comparability": "部分可比",
                "statement": "对象相近但衡量指标不同",
                "evidence_ids": ["E1", "E3"],
            }],
            primary=reviewed_primary,
            backup=None,
        )
        parsed_cmp = srv.validate_topics(json.dumps(reviewed_valid, ensure_ascii=False), allowed, paper_by_evidence=paper_map)
        self.assertEqual(parsed_cmp["outcome"], "可提出候选选题")
        self.assertEqual(parsed_cmp["comparison"][0]["comparability"], "部分可比")
        self.assertEqual(parsed_cmp["primary"]["feasibility"], reviewed_primary["feasibility"])

        # Same-paper comparison must fail
        same_paper_cmp = json.loads(json.dumps(reviewed_valid))
        same_paper_cmp["comparison"][0]["evidence_ids"] = ["E1", "E2"]
        with self.assertRaises(ValueError):
            srv.validate_topics(json.dumps(same_paper_cmp, ensure_ascii=False), allowed, paper_by_evidence=paper_map)

        # Inconsistent outcome (可提出候选选题 but primary is None) must fail
        inconsistent = json.loads(json.dumps(reviewed_valid))
        inconsistent["primary"] = None
        with self.assertRaises(ValueError):
            srv.validate_topics(json.dumps(inconsistent, ensure_ascii=False), allowed, paper_by_evidence=paper_map)


class TestStaticAssets(unittest.TestCase):
    """Verify required static assets and subpath deployment patches."""

    def test_static_assets_present_and_patched(self):
        mvp_html = (REPO_ROOT / "release-demo" / "index.html").read_text(encoding="utf-8")
        self.assertIn("new URL('api/ai/'", mvp_html)
        self.assertNotIn("http://127.0.0.1:18767", mvp_html)
        self.assertIn("feasibility:sample?.feasibility||''", mvp_html)
        self.assertIn("api/study/documents/", mvp_html)

        proto_html = (REPO_ROOT / "prototype" / "index.html").read_text(encoding="utf-8")
        self.assertIn("results.dataset.stale='true'", proto_html)

        pdf_bytes = (REPO_ROOT / "samples" / "fictional-english-study.pdf").read_bytes()
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))


class TestHTTPServerAndStorage(unittest.TestCase):
    """Integration tests against the HTTP Handler and SQLite encrypted storage."""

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
            return resp.status, resp.headers, raw
        finally:
            conn.close()

    def test_http_server_endpoints_and_origin_guard(self):
        for route, expected_fragment in (
            ("/", "Paper"),
            ("/prototype/", "Paper"),
        ):
            status, _, html = self._request("GET", route)
            self.assertEqual(status, 200)
            self.assertIn(expected_fragment, html)

        status, headers, _ = self._request("GET", "/samples/fictional-english-study.pdf")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"), "application/pdf")

        status, _, me_raw = self._request("GET", "/api/auth/me")
        self.assertEqual(status, 200)
        self.assertIsNone(json.loads(me_raw)["user"])

        allowed_origin = f"http://127.0.0.1:{self.port}"
        with patch.dict(os.environ, {"PAPER_ALLOWED_ORIGINS": allowed_origin}):
            status, _, _ = self._request("POST", "/api/ai/unknown", body=b"{}")
            self.assertEqual(status, 404)

            status, _, _ = self._request(
                "POST",
                "/api/ai/check",
                body=b"{}",
                headers={"Origin": "https://evil.example", "Content-Type": "application/json"},
            )
            self.assertEqual(status, 403)

            # MVP-10: unauthenticated AI check MUST return 401 even if Authorization header is supplied
            status, _, body = self._request(
                "POST",
                "/api/ai/check",
                body=json.dumps({"base_url": "https://api.example.com/v1"}).encode(),
                headers={
                    "Origin": allowed_origin,
                    "Authorization": "Bearer test-key",
                    "Content-Type": "application/json",
                },
            )
            self.assertEqual(status, 401)
            self.assertIn("登录", json.loads(body)["error"])

    def test_auth_encrypted_api_key_study_and_rate_limit_isolation(self):
        allowed_origin = f"http://127.0.0.1:{self.port}"
        email = "tester@example.com"
        password = "StrongPassword123!"
        secret_key = "sk-test-secret-1234567890"
        public_addr = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        real_getaddrinfo = socket.getaddrinfo

        def fake_getaddrinfo(host, port, *args, **kwargs):
            if host in ("127.0.0.1", "localhost"):
                return real_getaddrinfo(host, port, *args, **kwargs)
            return public_addr

        with patch.dict(os.environ, {"PAPER_ALLOWED_ORIGINS": allowed_origin}), \
             patch.object(srv.socket, "getaddrinfo", side_effect=fake_getaddrinfo):
            # 1. Register
            status, headers, raw = self._request(
                "POST",
                "/api/auth/register",
                body=json.dumps({"email": email, "password": password}).encode(),
                headers={"Origin": allowed_origin, "X-Real-IP": "203.0.113.1", "Content-Type": "application/json"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(raw)["email"], email)
            cookie = SimpleCookie()
            cookie.load(headers.get("Set-Cookie", ""))
            self.assertIn("paper_session", cookie)
            cookie_hdr = f"paper_session={cookie['paper_session'].value}"

            # 2. Authenticated invalid HTTP base_url returns 400
            status, _, body = self._request(
                "POST",
                "/api/ai/check",
                body=json.dumps({"base_url": "http://127.0.0.1"}).encode(),
                headers={
                    "Origin": allowed_origin,
                    "Cookie": cookie_hdr,
                    "Authorization": "Bearer test-key",
                    "Content-Type": "application/json",
                },
            )
            self.assertEqual(status, 400)
            self.assertIn("HTTPS", json.loads(body)["error"])

            # 3. Save encrypted API config
            status, _, raw = self._request(
                "POST",
                "/api/user/api-config",
                body=json.dumps({
                    "base_url": "https://api.example.com/v1",
                    "model": "gpt-4o-mini",
                    "api_key": secret_key,
                }).encode(),
                headers={
                    "Origin": allowed_origin,
                    "Cookie": cookie_hdr,
                    "Content-Type": "application/json",
                },
            )
            self.assertEqual(status, 200)
            user_meta = json.loads(raw)["user"]
            self.assertTrue(user_meta["has_key"])
            self.assertEqual(user_meta["api_key_mask"], "********")
            self.assertNotIn(secret_key, raw)

            with srv.storage.database() as db:
                row = db.execute("SELECT api_key FROM users WHERE email=?", (email,)).fetchone()
            self.assertNotIn(secret_key.encode(), row["api_key"])
            self.assertEqual(srv.storage.cipher().decrypt(row["api_key"]).decode(), secret_key)

            # 4. Study routes optimistic locking (revision 0 -> 1, stale revision -> 409)
            route_payload = [{"title": "测试路线", "ids": [], "notes": [], "feasibility": "手头有样例"}]
            status, _, raw = self._request(
                "POST",
                "/api/study/routes",
                body=json.dumps({"revision": 0, "routes": route_payload}).encode(),
                headers={"Origin": allowed_origin, "Cookie": cookie_hdr, "Content-Type": "application/json"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(raw)["revision"], 1)

            status, _, _ = self._request(
                "POST",
                "/api/study/routes",
                body=json.dumps({"revision": 0, "routes": route_payload}).encode(),
                headers={"Origin": allowed_origin, "Cookie": cookie_hdr, "Content-Type": "application/json"},
            )
            self.assertEqual(status, 409)

            # 5. Study documents upload, download, and DELETE
            doc_bytes = b"study notes content"
            status, _, raw = self._request(
                "POST",
                "/api/study/documents",
                body=json.dumps({"name": "notes.txt", "data": base64.b64encode(doc_bytes).decode()}).encode(),
                headers={"Origin": allowed_origin, "Cookie": cookie_hdr, "Content-Type": "application/json"},
            )
            self.assertEqual(status, 200)
            doc_id = json.loads(raw)["id"]

            status, _, raw = self._request("GET", f"/api/study/documents/{doc_id}", headers={"Cookie": cookie_hdr})
            self.assertEqual(status, 200)
            self.assertEqual(base64.b64decode(json.loads(raw)["data"]), doc_bytes)

            status, _, _ = self._request(
                "DELETE",
                f"/api/study/documents/{doc_id}",
                headers={"Origin": allowed_origin, "Cookie": cookie_hdr},
            )
            self.assertEqual(status, 200)

            status, _, _ = self._request("GET", f"/api/study/documents/{doc_id}", headers={"Cookie": cookie_hdr})
            self.assertEqual(status, 404)

            # 6. Proxy X-Real-IP rate-limit isolation: one IP locked out does not block another IP
            for _ in range(30):
                status, _, _ = self._request(
                    "POST",
                    "/api/auth/login",
                    body=json.dumps({"email": email, "password": "WrongPassword!"}).encode(),
                    headers={"Origin": allowed_origin, "X-Real-IP": "203.0.113.10", "Content-Type": "application/json"},
                )
                self.assertEqual(status, 401)
            status, _, _ = self._request(
                "POST",
                "/api/auth/login",
                body=json.dumps({"email": email, "password": password}).encode(),
                headers={"Origin": allowed_origin, "X-Real-IP": "203.0.113.10", "Content-Type": "application/json"},
            )
            self.assertEqual(status, 429)

            # Different X-Real-IP succeeds cleanly
            status, headers, _ = self._request(
                "POST",
                "/api/auth/login",
                body=json.dumps({"email": email, "password": password}).encode(),
                headers={"Origin": allowed_origin, "X-Real-IP": "203.0.113.11", "Content-Type": "application/json"},
            )
            self.assertEqual(status, 200)


if __name__ == "__main__":
    unittest.main()
