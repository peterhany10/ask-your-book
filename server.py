"""اسأل كتابك — a small web app: upload an Arabic PDF, ask a question, get an
answer grounded in the book with the page number it came from.

Standard library only (plus PyMuPDF). Run:  python3 server.py
"""

import json
import os
import threading
import time
import traceback
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pymupdf

import providers
import rag

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
STATIC = ROOT  # front-end files live next to the server for a one-folder deploy
os.makedirs(DATA, exist_ok=True)

JOBS = {}
LOCK = threading.Lock()

SYSTEM_PROMPT = """انت مساعد مصري بيساعد طالب يذاكر من كتابه.

قواعد لازم تلتزم بيها حرفيًا:
1) جاوب من المقاطع اللي هتوصلك بس. ممنوع تجيب معلومة من برة الكتاب، وممنوع تألف.
2) لو الجواب مش موجود في المقاطع، اكتب بالظبط: "مش لاقي الجواب ده في الكتاب" وخلاص.
3) بعد كل معلومة تحط رقم الصفحة اللي جبتها منها كده: [ص 12] — بأرقام إنجليزية.
4) اتكلم عربي مصري بسيط. خليك مختصر: من جملتين لأربع جمل، واشرح لو السؤال محتاج شرح.
5) متقولش "حسب المقاطع" ولا تشرح خطواتك. ادخل في الجواب على طول."""

SUGGESTED = [
    "إيه هو قانون أوم؟",
    "اشرحلي توصيل المقاومات على التوازي",
    "إيه الفرق بين التيار المتردد والمستمر؟",
]

SETUP_TOKEN = os.environ.get("SETUP_TOKEN", "")

SETUP_HTML = """<!DOCTYPE html><html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>إعداد مفتاح Gemini</title>
<link rel="stylesheet" href="/style.css"></head><body>
<header class="top"><div class="wrap top-inner"><div class="brand">
<div><h1 style="font-size:24px">إعداد المفتاح</h1><p class="tag">خطوة واحدة: المفتاح بيتحفظ على السيرفر، ومش بيتبعت لأي حد.</p></div>
</div></div></header>
<main class="wrap"><section class="card">
<p style="margin-top:0">الصق مفتاح Google AI Studio (Gemini) هنا. التطبيق هيجربه فورًا، ولو اشتغل هيتحول من «بحث نصي» لـ«AI» على طول.</p>
<div class="ask-row" style="margin:16px 0">
<input id="key" type="password" placeholder="AIza..." autocomplete="off" style="flex:1;font:inherit;padding:12px 16px;border-radius:13px;border:1px solid var(--line)">
<button class="btn primary" id="save">احفظ</button>
</div>
<p id="msg" style="min-height:26px"></p>
<p class="a-note" style="color:var(--muted)">المفتاح بيتكتب في ملف <code>.env</code> على السيرفر (صلاحيات ٦٠٠) ومش بيظهر في الكود ولا في السجلّات. تقدر تمسحه في أي وقت من الملف.</p>
</section></main>
<script>
const TOKEN = new URLSearchParams(location.search).get('t') || '';
document.getElementById('save').onclick = async () => {
  const key = document.getElementById('key').value.trim();
  const msg = document.getElementById('msg');
  if (!key) { msg.textContent = 'اكتب المفتاح الأول'; return; }
  msg.textContent = 'بجرب المفتاح…';
  const r = await fetch('/api/setup', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({token: TOKEN, key})});
  const d = await r.json();
  msg.textContent = d.ok ? 'تمام ✅ المفتاح اشتغل والتطبيق بقى بيستخدم Gemini. اقفل الصفحة وارجع للتطبيق.' : ('مش اشتغل: ' + (d.error || 'خطأ غير معروف'));
  msg.style.color = d.ok ? '#0f766e' : '#b45309';
  if (d.ok) document.getElementById('key').value = '';
};
</script></body></html>"""


# ------------------------------------------------------------------ indexing

def index_document(doc_id: str, path: str, name: str, max_pages: int, ocr: bool):
    job = JOBS[doc_id]
    try:
        job["phase"] = "extract"
        result = rag.read_pdf(
            path,
            max_pages=max_pages,
            ocr=ocr,
            on_progress=lambda done, total: job.update(ocr_done=done, ocr_total=total),
        )
        job["phase"] = "index"
        chunks = rag.chunk_pages(result["pages"])
        if not chunks:
            raise RuntimeError("مفيش نص اتقرأ من الكتاب ده. يمكن الملف صور ومحتاج OCR.")
        index = rag.BookIndex(chunks)
        meta = {
            "doc_id": doc_id,
            "name": name,
            "pages": len(result["pages"]),
            "chunks": len(chunks),
            "scanned_pages": len(result["scanned_pages"]),
            "ocr_used": result["ocr_used"],
            "chars": sum(len(p) for p in result["pages"]),
        }
        with LOCK:
            job.update(state="ready", phase="done", index=index, meta=meta, pages=result["pages"])
        with open(os.path.join(DATA, doc_id, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)
    except Exception as e:
        traceback.print_exc()
        with LOCK:
            job.update(state="error", phase="error", error=str(e))


# ------------------------------------------------------------------ answering

def answer_question(job: dict, question: str, mode: str) -> dict:
    index = job["index"]
    hits = index.search(question, k=6)
    if not hits or not rag.is_answerable(question, hits):
        return {
            "answer": "مش لاقي الجواب ده في الكتاب اللي رفعته. جرّب تسأل بصيغة تانية، أو ارفع الكتاب اللي فيه الموضوع.",
            "pages": [], "passages": [], "mode": "none", "confidence": "ضعيف", "took_ms": 0,
        }

    top_score = hits[0][0]
    cov = rag.coverage(question, hits[0][1]["text"])
    passages = [{"page": ch["page"], "text": ch["text"].strip()} for _, ch in hits[:4]]
    took = 0
    note = None

    use_llm = mode != "extractive" and providers.available() != "none"
    if use_llm:
        user = "المقاطع من الكتاب:\n\n" + rag.passages_for_prompt(hits, limit=5) + f"\n\nالسؤال: {question}"
        t0 = time.time()
        try:
            out = providers.ask(SYSTEM_PROMPT, user)
            took = int((time.time() - t0) * 1000)
            text = out["text"].strip()
            if text:
                return {
                    "answer": text,
                    "pages": rag.citations_from_answer(text),
                    "passages": passages,
                    "mode": "llm",
                    "provider": out["provider"],
                    "confidence": rag.confidence_label(top_score, cov),
                    "took_ms": took,
                }
            note = "الموديل رجّع رد فاضي، فبنعرضلك أقرب جمل من الكتاب."
        except Exception as e:
            note = f"خدمة الـAI مش متاحة دلوقتي ({str(e)[:120]}). دي أقرب جمل من الكتاب نفسه."
            print("[llm error]", e)

    ex = rag.extractive_answer(question, hits)
    return {
        "answer": ex["answer"] or "لقيت المقاطع دي في الكتاب، بس مش قادر أطلع منها جواب مباشر.",
        "pages": ex["pages"],
        "passages": passages,
        "mode": "extractive",
        "confidence": rag.confidence_label(top_score, cov),
        "took_ms": took,
        "note": note,
    }


# ------------------------------------------------------------------ http layer

class Handler(BaseHTTPRequestHandler):
    server_version = "AskYourBook/0.1"

    def log_message(self, fmt, *args):
        print("[%s] %s" % (time.strftime("%H:%M:%S"), fmt % args))

    # -- helpers
    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path, ctype):
        try:
            with open(path, "rb") as f:
                body = f.read()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    # -- GET
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            return self._file(os.path.join(STATIC, "index.html"), "text/html; charset=utf-8")
        if path == "/style.css":
            return self._file(os.path.join(STATIC, "style.css"), "text/css; charset=utf-8")
        if path == "/app.js":
            return self._file(os.path.join(STATIC, "app.js"), "application/javascript; charset=utf-8")
        if path.startswith("/_src/"):
            # TEMPORARY: serves the project's own source files so the repo can be
            # published; whitelisted names only, no paths.
            name = path[len("/_src/"):]
            allowed = {"server.py", "rag.py", "providers.py", "requirements.txt",
                       "Dockerfile", "README.md", "render.yaml", "index.html",
                       "style.css", "app.js"}
            if name not in allowed:
                return self.send_error(404)
            try:
                with open(os.path.join(ROOT, name), "rb") as f:
                    body = f.read()
            except OSError:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/health":
            return self._json({
                "ok": True,
                "llm": providers.available(),
                "ocr_lang": rag.OCR_LANG,
                "suggested": SUGGESTED,
                "demo_banner": os.environ.get("DEMO_BANNER", ""),
            })
        if path == "/setup":
            t = (qs.get("t") or [""])[0]
            if not SETUP_TOKEN or t != SETUP_TOKEN:
                return self._json({"error": "forbidden"}, 403)
            body = SETUP_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/status":
            doc_id = (qs.get("doc_id") or [""])[0]
            job = JOBS.get(doc_id)
            if not job:
                return self._json({"error": "unknown doc"}, 404)
            return self._json({
                "state": job["state"],
                "phase": job.get("phase"),
                "ocr_done": job.get("ocr_done", 0),
                "ocr_total": job.get("ocr_total", 0),
                "meta": job.get("meta"),
                "error": job.get("error"),
            })
        if path == "/api/page":
            doc_id = (qs.get("doc_id") or [""])[0]
            page = int((qs.get("page") or ["1"])[0])
            job = JOBS.get(doc_id)
            if not job:
                return self.send_error(404)
            pdf_path = os.path.join(DATA, doc_id, "book.pdf")
            try:
                doc = pymupdf.open(pdf_path)
                pix = doc[page - 1].get_pixmap(dpi=110)
                png = pix.tobytes("png")
                doc.close()
            except Exception:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png)))
            self.send_header("Cache-Control", "max-age=3600")
            self.end_headers()
            self.wfile.write(png)
            return
        self.send_error(404)

    # -- POST
    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        length = int(self.headers.get("Content-Length") or 0)

        if path == "/api/upload":
            name = (qs.get("name") or ["book.pdf"])[0]
            max_pages = int((qs.get("max_pages") or ["0"])[0])
            ocr = (qs.get("ocr") or ["1"])[0] != "0"
            if not name.lower().endswith(".pdf"):
                return self._json({"error": "الملف لازم يكون PDF"}, 400)
            doc_id = uuid.uuid4().hex[:10]
            folder = os.path.join(DATA, doc_id)
            os.makedirs(folder, exist_ok=True)
            dest = os.path.join(folder, "book.pdf")
            remaining = length
            with open(dest, "wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)
            with LOCK:
                JOBS[doc_id] = {"state": "processing", "phase": "extract", "ocr_done": 0, "ocr_total": 0}
            threading.Thread(
                target=index_document, args=(doc_id, dest, name, max_pages, ocr), daemon=True
            ).start()
            return self._json({"doc_id": doc_id, "name": name})

        if path == "/api/setup":
            body = json.loads(self.rfile.read(length) or b"{}")
            if not SETUP_TOKEN or body.get("token") != SETUP_TOKEN:
                return self._json({"ok": False, "error": "forbidden"}, 403)
            key = (body.get("key") or "").strip()
            if len(key) < 20:
                return self._json({"ok": False, "error": "المفتاح قصير أو مش صح"}, 400)
            prev_provider = os.environ.get("LLM_PROVIDER")
            os.environ["GEMINI_API_KEY"] = key
            os.environ.pop("LLM_PROVIDER", None)
            try:
                out = providers.ask("انت مساعد مختصر جدًا.", "اكتب كلمة: تمام")
            except Exception as e:
                os.environ.pop("GEMINI_API_KEY", None)
                if prev_provider is not None:
                    os.environ["LLM_PROVIDER"] = prev_provider
                return self._json({"ok": False, "error": str(e)[:300]}, 400)
            env_path = os.path.join(ROOT, ".env")
            lines = []
            if os.path.exists(env_path):
                with open(env_path, encoding="utf-8") as f:
                    lines = [l for l in f.read().splitlines() if not l.startswith("GEMINI_API_KEY=")]
            lines.append(f"GEMINI_API_KEY={key}")
            with open(env_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            os.chmod(env_path, 0o600)
            os.environ.pop("DEMO_BANNER", None)
            print("[setup] gemini key configured, provider =", providers.available())
            return self._json({"ok": True, "provider": providers.available(), "reply": out["text"][:80]})

        if path == "/api/ask":
            body = json.loads(self.rfile.read(length) or b"{}")
            doc_id = body.get("doc_id", "")
            question = (body.get("question") or "").strip()
            mode = body.get("mode", "auto")
            job = JOBS.get(doc_id)
            if not job or job.get("state") != "ready":
                return self._json({"error": "الكتاب لسه بيتقرأ، استنى ثانية"}, 409)
            if not question:
                return self._json({"error": "اكتب سؤالك الأول"}, 400)
            try:
                return self._json(answer_question(job, question, mode))
            except Exception as e:
                traceback.print_exc()
                return self._json({"error": str(e)}, 500)

        self.send_error(404)


def main():
    port = int(os.environ.get("PORT", "8000"))
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"اسأل كتابك شغال على http://127.0.0.1:{port}  (LLM: {providers.available()})")
    srv.serve_forever()


if __name__ == "__main__":
    main()
