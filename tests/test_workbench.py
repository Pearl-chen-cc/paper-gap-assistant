"""Automated tests for Paper Research-Gap Mining Workbench (MVP)."""

import http.client
import importlib.util
import json
import os
import socket
import threading
import unittest
from http.server import ThreadingHTTPServer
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


class TestStaticAssets(unittest.TestCase):
    """Verify required static assets and subpath deployment patches."""

    def test_static_assets_present_and_patched(self):
        mvp_html = (REPO_ROOT / "release-demo" / "index.html").read_text(encoding="utf-8")
        self.assertIn("new URL('api/ai/'", mvp_html)
        self.assertNotIn("http://127.0.0.1:18767", mvp_html)

        proto_html = (REPO_ROOT / "prototype" / "index.html").read_text(encoding="utf-8")
        self.assertIn("results.dataset.stale='true'", proto_html)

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

            status, body = self._request(
                "POST",
                "/api/ai/check",
                body=b"{}",
                headers={"Origin": allowed_origin, "Content-Type": "application/json"},
            )
            self.assertEqual(status, 400)
            self.assertIn("API Key", json.loads(body)["error"])

            status, body = self._request(
                "POST",
                "/api/ai/check",
                body=json.dumps({"base_url": "http://127.0.0.1"}).encode(),
                headers={
                    "Origin": allowed_origin,
                    "Authorization": "Bearer test-key",
                    "Content-Type": "application/json",
                },
            )
            self.assertEqual(status, 400)
            self.assertIn("HTTPS", json.loads(body)["error"])


if __name__ == "__main__":
    unittest.main()
