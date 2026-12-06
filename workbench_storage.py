"""Persistent storage and account routes for Paper."""

import base64
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from http.cookies import CookieError, SimpleCookie
from pathlib import Path

from cryptography.fernet import Fernet

DATA = Path(os.environ.get("PAPER_DATA_DIR", Path(__file__).resolve().parent / "data"))
SESSION_SECONDS = 30 * 86400
DEMO_EMAIL = "demo@paper.local"
DEMO_PASSWORD = "DemoPaper2026!"


def _pdf_escape(text):
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_minimal_pdf(pages_lines):
    """Build a valid minimal multi-page PDF-1.4 document with Helvetica text."""
    objects = []
    font_obj_num = 3 + len(pages_lines) * 2
    kid_refs = " ".join(f"{3 + i * 2} 0 R" for i in range(len(pages_lines)))
    objects.append("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kid_refs}] /Count {len(pages_lines)} >>\nendobj\n")
    for i, lines in enumerate(pages_lines):
        page_num = 3 + i * 2
        stream_num = page_num + 1
        ops = ["BT /F1 12 Tf 40 740 Td 18 TL"]
        for j, line in enumerate(lines):
            prefix = "T* " if j else ""
            ops.append(f"{prefix}({_pdf_escape(line)}) Tj")
        ops.append("ET")
        stream = " ".join(ops).encode("latin1")
        objects.append(
            f"{page_num} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 700 792] "
            f"/Resources << /Font << /F1 {font_obj_num} 0 R >> >> /Contents {stream_num} 0 R >>\nendobj\n"
        )
        objects.append(
            f"{stream_num} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin1")
            + stream
            + b"\nendstream\nendobj\n"
        )
    objects.append(f"{font_obj_num} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    chunks = [b"%PDF-1.4\n"]
    offsets = [0]
    for obj in objects:
        offsets.append(sum(len(c) for c in chunks))
        chunks.append(obj.encode("latin1") if isinstance(obj, str) else obj)
    xref_pos = sum(len(c) for c in chunks)
    xref = [f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin1")]
    for off in offsets[1:]:
        xref.append(f"{off:010d} 00000 n \n".encode("latin1"))
    xref.append(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin1"))
    return b"".join(chunks + xref)


def ensure_demo_account():
    """Idempotently create demo@paper.local, bind default encrypted API key if configured, and seed 3 sample PDFs."""
    now = int(time.time())
    default_key = os.environ.get("PAPER_DEFAULT_API_KEY", "").strip()
    default_base = os.environ.get("PAPER_DEFAULT_BASE_URL", "https://www.autodl.art/api/v1").strip().rstrip("/")
    default_model = os.environ.get("PAPER_DEFAULT_MODEL", "DeepSeek-V4.1-Flash-1017").strip()
    with database() as db:
        row = db.execute("SELECT id, api_key, base_url, model FROM users WHERE email=?", (DEMO_EMAIL,)).fetchone()
        if row:
            uid = row["id"]
        else:
            salt = secrets.token_bytes(16)
            uid = db.execute(
                "INSERT INTO users(email,salt,password) VALUES(?,?,?)",
                (DEMO_EMAIL, salt, password_hash(DEMO_PASSWORD, salt)),
            ).lastrowid
        if default_key and (
            not row or not row["api_key"] or row["base_url"] != default_base or row["model"] != default_model
        ):
            encrypted = cipher().encrypt(default_key.encode())
            db.execute(
                "UPDATE users SET api_key=?, base_url=?, model=? WHERE id=?",
                (encrypted, default_base, default_model, uid),
            )
        root = Path(__file__).resolve().parent
        sample_path = root / "samples" / "fictional-english-study.pdf"
        if not sample_path.exists():
            sample_path = root / "release-demo" / "samples" / "fictional-english-study.pdf"
        pdf1 = sample_path.read_bytes() if sample_path.exists() else _build_minimal_pdf([
            ["Fictional study: Community room booking. We compare scheduled bookings and",
             "actual arrivals across two fictional sites."],
            ["Methods: The unit is one booking. Attendance is measured as arrivals divided",
             "by scheduled bookings. This example contains no real participant data."],
        ])
        id1 = hashlib.sha256(pdf1).hexdigest()
        paper1 = {
            "id": id1,
            "title": "Fictional Study: Community Room Booking & Attendance",
            "filename": "fictional-english-study.pdf",
            "pageCount": 2,
            "pages": [
                {"page": 1, "text": "Fictional study: Community room booking. We compare scheduled bookings and actual arrivals across two fictional sites."},
                {"page": 2, "text": "Methods: The unit is one booking. Attendance is measured as arrivals divided by scheduled bookings. This example contains no real participant data."},
            ],
            "read": True,
            "note": "样例文献 1：区分预约提交量与实际到场率两个统计口径，无真实参与者数据。",
            "kind": "pdf",
            "added": now * 1000,
            "annotations": [
                {"page": 2, "text": "Attendance is measured as arrivals divided by scheduled bookings.", "comment": "口径定义清晰，可作为指标拆分对照参考", "dimension": "指标"}
            ],
        }
        pdf2 = _build_minimal_pdf([
            ["Fictional study: Generative AI and junior developer task completion.",
             "Controlled trial of 120 early-career developers measuring ticket resolution time."],
            ["Results and boundary: Task completion speed rose by 18 percent over four weeks,",
             "whereas firm-level hiring headcount and long-term wages were not measured."],
        ])
        id2 = hashlib.sha256(pdf2).hexdigest()
        paper2 = {
            "id": id2,
            "title": "Generative AI and Early-Career Developer Tasks (Demo)",
            "filename": "fictional-ai-employment-demo.pdf",
            "pageCount": 2,
            "pages": [
                {"page": 1, "text": "Fictional study: Generative AI and junior developer task completion. Controlled trial of 120 early-career developers measuring ticket resolution time."},
                {"page": 2, "text": "Results and boundary: Task completion speed rose by 18 percent over four weeks, whereas firm-level hiring headcount and long-term wages were not measured."},
            ],
            "read": True,
            "note": "样例文献 2：短期任务完成速度提升 18%，但未追踪企业招聘人数与长期工资变化。",
            "kind": "pdf",
            "added": now * 1000 + 1,
            "annotations": [
                {"page": 2, "text": "Task completion speed rose by 18 percent over four weeks, whereas firm-level hiring headcount and long-term wages were not measured.", "comment": "任务效率与就业/工资指标存在适用边界差异", "dimension": "适用范围"}
            ],
        }
        pdf3 = _build_minimal_pdf([
            ["Fictional study: Generative AI exposure and entry-level software job postings.",
             "Twelve-month panel of 340 firms tracking junior and senior hiring ads."],
            ["Findings and limits: Entry-level postings declined by 11 percent in high-exposure",
             "roles while senior roles were stable. Individual task speed and wages were not observed."],
        ])
        id3 = hashlib.sha256(pdf3).hexdigest()
        paper3 = {
            "id": id3,
            "title": "Generative AI Exposure and Entry-Level Job Postings (Demo)",
            "filename": "fictional-ai-hiring-panel-demo.pdf",
            "pageCount": 2,
            "pages": [
                {"page": 1, "text": "Fictional study: Generative AI exposure and entry-level software job postings. Twelve-month panel of 340 firms tracking junior and senior hiring ads."},
                {"page": 2, "text": "Findings and limits: Entry-level postings declined by 11 percent in high-exposure roles while senior roles were stable. Individual task speed and wages were not observed."},
            ],
            "read": True,
            "note": "样例文献 3：高暴露岗位初级招聘广告下降 11%，资深岗位稳定，但未观测个体任务效率与工资。",
            "kind": "pdf",
            "added": now * 1000 + 2,
            "annotations": [
                {"page": 2, "text": "Entry-level postings declined by 11 percent in high-exposure roles while senior roles were stable. Individual task speed and wages were not observed.", "comment": "企业招聘端与个体效率端指标尚未在同一样本中联合测量", "dimension": "数据"}
            ],
        }
        db.execute("INSERT OR IGNORE INTO papers VALUES(?,?,?,?)", (uid, id1, json.dumps(paper1, ensure_ascii=False), pdf1))
        db.execute("INSERT OR IGNORE INTO papers VALUES(?,?,?,?)", (uid, id2, json.dumps(paper2, ensure_ascii=False), pdf2))
        db.execute("INSERT OR IGNORE INTO papers VALUES(?,?,?,?)", (uid, id3, json.dumps(paper3, ensure_ascii=False), pdf3))
        db.execute(
            "INSERT INTO profiles VALUES(?,?) ON CONFLICT(user_id) DO NOTHING",
            (uid, "生成式 AI, 早期职业劳动者, 任务效率与初级岗位招聘"),
        )
    return uid


@contextmanager
def database():
    connection = sqlite3.connect(DATA / "paper.sqlite3", timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        with connection:
            yield connection
    finally:
        connection.close()


def setup():
    DATA.mkdir(mode=0o700, parents=True, exist_ok=True)
    key_file = DATA / "api-encryption.key"
    db_file = DATA / "paper.sqlite3"
    if not os.environ.get("PAPER_SECRET_KEY") and not key_file.exists():
        if db_file.exists():
            raise RuntimeError("Database exists but its encryption key is missing. Restore both files.")
        with os.fdopen(os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
            file.write(Fernet.generate_key())
    cipher()
    with database() as db:
        db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS users(
                id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, salt BLOB NOT NULL,
                password BLOB NOT NULL, api_key BLOB, base_url TEXT, model TEXT
            );
            CREATE TABLE IF NOT EXISTS sessions(
                token TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), expires INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS papers(
                user_id INTEGER NOT NULL REFERENCES users(id), id TEXT NOT NULL,
                metadata TEXT NOT NULL, pdf BLOB, PRIMARY KEY(user_id,id)
            );
            CREATE TABLE IF NOT EXISTS profiles(
                user_id INTEGER PRIMARY KEY REFERENCES users(id), interests TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS study_routes(
                user_id INTEGER PRIMARY KEY REFERENCES users(id), revision INTEGER NOT NULL, payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS study_documents(
                user_id INTEGER NOT NULL REFERENCES users(id), id TEXT NOT NULL,
                name TEXT NOT NULL, data BLOB NOT NULL, created INTEGER NOT NULL, PRIMARY KEY(user_id,id)
            );
            CREATE TABLE IF NOT EXISTS auth_attempts(
                address TEXT PRIMARY KEY, since INTEGER NOT NULL, count INTEGER NOT NULL
            );
        """)


def password_hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1)


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def cipher():
    configured = os.environ.get("PAPER_SECRET_KEY")
    return Fernet(configured.encode() if configured else (DATA / "api-encryption.key").read_bytes())


def session_token(handler):
    try:
        cookie = SimpleCookie(handler.headers.get("Cookie", "")).get("paper_session")
        return cookie.value if cookie and len(cookie.value) <= 64 else ""
    except CookieError:
        return ""


def user_for(handler):
    token = session_token(handler)
    if not token:
        return None
    with database() as db:
        return db.execute("""SELECT users.* FROM sessions JOIN users ON users.id=sessions.user_id
                             WHERE token=? AND expires>?""", (token_hash(token), int(time.time()))).fetchone()


def session_cookie(token, secure, age):
    cookie = f"paper_session={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age={age}"
    return cookie + ("; Secure" if secure else "")


def client_address(handler):
    peer = handler.client_address[0]
    if peer in ("127.0.0.1", "::1"):
        real_ip = handler.headers.get("X-Real-IP", "").strip()
        if real_ip:
            try:
                return str(ipaddress.ip_address(real_ip))
            except ValueError:
                pass
    return peer


def authenticate(handler, data, path):
    email, password = data.get("email"), data.get("password")
    if (not isinstance(email, str) or len(email) > 254
            or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email.strip())
            or not isinstance(password, str) or not 8 <= len(password) <= 128):
        return 400, {"error": "请输入有效邮箱及 8–128 位密码。"}, None
    email = email.strip().lower()
    now = int(time.time())
    salt = secrets.token_bytes(16)
    with database() as db:
        db.execute("DELETE FROM auth_attempts WHERE since<=?", (now-300,))
        address = client_address(handler)
        attempt_row = db.execute("SELECT count FROM auth_attempts WHERE address=?", (address,)).fetchone()
        if attempt_row and attempt_row[0] >= 30:
            return 429, {"error": "尝试次数过多，请五分钟后重试。"}, None
        if path.endswith("/register"):
            db.execute("""INSERT INTO auth_attempts VALUES(?,?,1)
                          ON CONFLICT(address) DO UPDATE SET count=count+1""", (address,now))
            try:
                user_id = db.execute("INSERT INTO users(email,salt,password) VALUES(?,?,?)",
                                     (email,salt,password_hash(password,salt))).lastrowid
            except sqlite3.IntegrityError:
                return 409, {"error": "该邮箱已注册，请登录。"}, None
        else:
            if email == DEMO_EMAIL:
                ensure_demo_account()
            user = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
            candidate = password_hash(password, user["salt"] if user else salt)
            if not user or not hmac.compare_digest(user["password"], candidate):
                db.execute("""INSERT INTO auth_attempts VALUES(?,?,1)
                              ON CONFLICT(address) DO UPDATE SET count=count+1""", (address,now))
                return 401, {"error": "邮箱或密码错误。"}, None
            db.execute("DELETE FROM auth_attempts WHERE address=?", (address,))
            user_id = user["id"]
        token = secrets.token_urlsafe(32)
        db.execute("DELETE FROM sessions WHERE expires<=? OR token=?", (now, token_hash(session_token(handler))))
        db.execute("INSERT INTO sessions VALUES(?,?,?)", (token_hash(token),user_id,now+SESSION_SECONDS))
    return 200, {"id":user_id,"email":email}, token


def metadata(user):
    return {"id":user["id"], "email":user["email"], "has_key":bool(user["api_key"]),
            "base_url":user["base_url"], "model":user["model"],
            "api_key_mask": "********" if user["api_key"] else None}


def study_get(handler, path):
    user = user_for(handler)
    if not user:
        handler.reply(401, {"error": "请先登录。"})
        return
    with database() as db:
        if path == "/api/study":
            routes = db.execute("SELECT revision,payload FROM study_routes WHERE user_id=?", (user["id"],)).fetchone()
            documents = db.execute("""SELECT id,name,length(data) AS size,created FROM study_documents
                                      WHERE user_id=? ORDER BY created DESC,id""", (user["id"],)).fetchall()
            handler.reply(200, {"revision": routes[0] if routes else 0,
                                "routes": json.loads(routes[1]) if routes else [], "documents": [dict(row) for row in documents]})
        else:
            document = db.execute("SELECT name,data FROM study_documents WHERE user_id=? AND id=?",
                                  (user["id"], path.rsplit("/", 1)[-1])).fetchone()
            if not document:
                handler.reply(404, {"error": "找不到过程文档。"})
                return
            handler.reply(200, {"name": document[0], "data": base64.b64encode(document[1]).decode()})


def study_post(handler, path, uid):
    data = handler.read_json(14_100_000 if path == "/api/study/documents" else 4_000_000)
    with database() as db:
        db.execute("BEGIN IMMEDIATE")
        if path == "/api/study/routes":
            routes, revision = data["routes"], data["revision"]
            if type(revision) is not int or not isinstance(routes, list) or any(
                not isinstance(route, dict) or not isinstance(route.get("title"), str)
                or not isinstance(route.get("ids"), list) or not isinstance(route.get("notes"), list)
                for route in routes
            ):
                raise ValueError
            row = db.execute("SELECT revision FROM study_routes WHERE user_id=?", (uid,)).fetchone()
            if revision != (row[0] if row else 0):
                handler.reply(409, {"error": "另一设备已更新学习档案。请先复制当前改动，再刷新查看最新版本。"})
                return
            db.execute("""INSERT INTO study_routes VALUES(?,?,?) ON CONFLICT(user_id)
                          DO UPDATE SET revision=excluded.revision,payload=excluded.payload""",
                       (uid, revision + 1, json.dumps(routes, ensure_ascii=False)))
            result = {"revision": revision + 1}
        else:
            name = data["name"]
            if not isinstance(name, str) or not 0 < len(name.strip()) <= 180 or re.search(r"[\x00-\x1f/\\]", name):
                raise ValueError
            blob = base64.b64decode(data["data"], validate=True)
            if not 0 < len(blob) <= 10 * 1024 * 1024:
                raise ValueError
            total = db.execute("SELECT COALESCE(SUM(length(data)),0) FROM study_documents WHERE user_id=?", (uid,)).fetchone()[0]
            if total + len(blob) > 100 * 1024 * 1024:
                handler.reply(413, {"error": "过程文档已达到 100 MB 的账号容量。"})
                return
            identifier = secrets.token_hex(16)
            db.execute("INSERT INTO study_documents VALUES(?,?,?,?,?)", (uid, identifier, name, blob, int(time.time())))
            result = {"id": identifier}
    handler.reply(200, result)


def get(handler):
    path = handler.path
    if path == "/api/study" or path.startswith("/api/study/documents/"):
        study_get(handler, path)
        return True
    if path not in {"/api/account", "/api/library"} and not path.startswith("/api/library/pdf/"):
        return False
    user = user_for(handler)
    if path == "/api/account":
        if user and user["email"] == DEMO_EMAIL and not user["api_key"] and os.environ.get("PAPER_DEFAULT_API_KEY", "").strip():
            ensure_demo_account()
            user = user_for(handler)
        ai_fallback = "llm" if os.environ.get("PAPER_DEFAULT_API_KEY", "").strip() else "builtin"
        handler.reply(200, {"user": metadata(user) if user else None, "ai_fallback": ai_fallback})
    elif not user:
        handler.reply(401, {"error":"请先登录。"})
    else:
        with database() as db:
            if path == "/api/library":
                papers = db.execute("SELECT metadata FROM papers WHERE user_id=?", (user["id"],)).fetchall()
                profile = db.execute("SELECT interests FROM profiles WHERE user_id=?", (user["id"],)).fetchone()
                handler.reply(200, {"papers":[json.loads(row[0]) for row in papers],
                                    "interests":profile[0] if profile else ""})
            else:
                identifier = path.rsplit("/",1)[-1]
                row = db.execute("SELECT pdf FROM papers WHERE user_id=? AND id=?",
                                 (user["id"],identifier)).fetchone()
                if not row or row[0] is None:
                    handler.reply(404, {"error":"找不到论文文件。"})
                else:
                    handler.send_response(200)
                    handler.send_header("Content-Type","application/pdf")
                    handler.send_header("Content-Disposition",'inline; filename="paper.pdf"')
                    handler.send_header("X-Content-Type-Options","nosniff")
                    handler.send_header("Cache-Control","no-store")
                    handler.send_header("Content-Length",str(len(row[0])))
                    handler.end_headers()
                    handler.wfile.write(row[0])
    return True


def post(handler, path, origin, validate_base):
    secure = origin.startswith("https://") or (
        handler.client_address[0] in ("127.0.0.1", "::1")
        and handler.headers.get("X-Forwarded-Proto", "").lower() == "https"
    )
    if path == "/api/account/demo":
        uid = ensure_demo_account()
        now = int(time.time())
        token = secrets.token_urlsafe(32)
        with database() as db:
            db.execute("DELETE FROM sessions WHERE expires<=? OR token=?", (now, token_hash(session_token(handler))))
            db.execute("INSERT INTO sessions VALUES(?,?,?)", (token_hash(token), uid, now + SESSION_SECONDS))
        handler.reply(200, {"id": uid, "email": DEMO_EMAIL}, session_cookie(token, secure, SESSION_SECONDS))
        return
    if path in ("/api/account/register","/api/account/login"):
        data = handler.read_json(8192)
        status, result, token = authenticate(handler, data, path)
        handler.reply(status,result,session_cookie(token,secure,SESSION_SECONDS) if token else None)
        return
    user = user_for(handler)
    if not user:
        handler.reply(401, {"error":"请先注册或登录。"})
        return
    uid = user["id"]
    if path in ("/api/study/routes", "/api/study/documents"):
        study_post(handler, path, uid)
        return
    if path == "/api/account/logout":
        with database() as db:
            db.execute("DELETE FROM sessions WHERE token=?", (token_hash(session_token(handler)),))
        handler.reply(200, {"ok":True},session_cookie("",secure,0))
        return
    if path == "/api/account/key":
        data = handler.read_json(8192)
        demo_protected = user["email"] == DEMO_EMAIL and bool(os.environ.get("PAPER_DEFAULT_API_KEY", "").strip())
        if data.get("clear"):
            if demo_protected:
                handler.reply(403, {"error": "演示账号已预置平台体验 Key，不支持清除；如需测试清除或自定义 Key 请注册独立账号。"})
                return
            with database() as db:
                db.execute("UPDATE users SET api_key=NULL,base_url=NULL,model=NULL WHERE id=?", (uid,))
        else:
            key, model = data.get("api_key", data.get("key")), data.get("model")
            if not isinstance(model,str) or not 0<len(model)<=250:
                raise ValueError
            base = validate_base(data["base_url"].strip())
            if demo_protected and (key or base != user["base_url"]):
                handler.reply(403, {"error": "演示账号已锁定预置平台 Key；可在当前平台获取并切换模型，如需填写个人 Key 请注册独立账号。"})
                return
            if key:
                if not isinstance(key,str) or not re.fullmatch(r"[!-~]{1,512}",key):
                    raise ValueError
                encrypted = cipher().encrypt(key.encode())
            elif user["api_key"] and base==user["base_url"]:
                encrypted = user["api_key"]
            else:
                raise ValueError
            with database() as db:
                db.execute("UPDATE users SET api_key=?,base_url=?,model=? WHERE id=?", (encrypted,base,model,uid))
        handler.reply(200, {"user":metadata(user_for(handler))})
        return
    data = handler.read_json(42*1024*1024 if path=="/api/library/upload" else 8*1024*1024)
    with database() as db:
        if path=="/api/library/profile":
            interests = data["interests"]
            if not isinstance(interests,str) or len(interests)>500:
                raise ValueError
            db.execute("INSERT INTO profiles VALUES(?,?) ON CONFLICT(user_id) DO UPDATE SET interests=excluded.interests",(uid,interests))
        else:
            paper = data["paper"]
            identifier = paper["id"]
            kind = paper["kind"]
            compute_id = path == "/api/library/upload" and identifier is None
            if ((not compute_id and (not isinstance(identifier,str) or not 0<len(identifier)<=400))
                    or kind not in ("pdf","note")
                    or not isinstance(paper["title"],str) or not isinstance(paper["pages"],list)
                    or any(type(page.get("page")) is not int or page["page"]<1 or not isinstance(page.get("text"),str)
                           for page in paper["pages"])):
                raise ValueError
            if path=="/api/library/upload":
                pdf = base64.b64decode(data["pdf"],validate=True)
                if (kind!="pdf" or not 0<len(pdf)<=25*1024*1024 or b"%PDF-" not in pdf[:1024]
                       ):
                    raise ValueError
                digest = hashlib.sha256(pdf).hexdigest()
                if not compute_id and digest != identifier:
                    raise ValueError
                paper["id"] = digest
                inserted = db.execute(
                    "INSERT INTO papers VALUES(?,?,?,?) ON CONFLICT(user_id,id) DO NOTHING",
                    (uid, digest, json.dumps(paper, ensure_ascii=False), pdf),
                ).rowcount
                result = {"ok": True, "id": digest, "duplicate": not inserted}
            elif kind=="note":
                db.execute("""INSERT INTO papers VALUES(?,?,?,NULL)
                              ON CONFLICT(user_id,id) DO UPDATE SET metadata=excluded.metadata
                              WHERE papers.pdf IS NULL""",(uid,identifier,json.dumps(paper,ensure_ascii=False)))
            else:
                db.execute("BEGIN IMMEDIATE")
                existing = db.execute("SELECT metadata FROM papers WHERE user_id=? AND id=? AND pdf IS NOT NULL",
                                      (uid,identifier)).fetchone()
                if not existing:
                    raise ValueError
                stored = json.loads(existing[0])
                for field in ("note","read","marks","annotations"):
                    if field in paper:
                        stored[field] = paper[field]
                db.execute("UPDATE papers SET metadata=? WHERE user_id=? AND id=?",
                           (json.dumps(stored,ensure_ascii=False),uid,identifier))
    handler.reply(200, result if path == "/api/library/upload" else {"ok":True})
