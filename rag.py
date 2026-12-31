"""اسأل كتابك — RAG core.

PDF pages -> Arabic-normalised text -> chunks -> BM25 retrieval -> grounded answer
with page citations. No external service is needed for this layer: it always works.
"""

import math
import os
import re
import tempfile
import threading
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pymupdf

OCR_LANG = os.environ.get("OCR_LANG", "ara")
OCR_CACHE = os.environ.get("OCR_CACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "_ocr_cache"))
MIN_TEXT_CHARS = 40      # a page with less text than this is treated as scanned
CHUNK_CHARS = 700        # target chunk size, in characters
CHUNK_OVERLAP = 1        # sentences of overlap between neighbouring chunks

# ---------------------------------------------------------------- normalisation

_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

STOPWORDS = set("""
من في على الى عن مع هذا هذه ذلك تلك هؤلاء الذي التي الذين اللذين ما ماذا لماذا كيف
هل ثم قد كان كانت يكون تكون هو هي هم هن انا انت انتم ان اذا اذ كل بعض غير بين عند
بعد قبل حتى كما لكن و يا اي ايضا كذلك فيه فيها به بها له لها منه منها عليه عليها
الى انه انها ولا وما فهو وهي هناك هنالك حيث الان الآن اكثر اقل جدا مثلا مثل نحو
عندما بينما سوف ليس ليست كانتا كانوا هناك ايضا يمكن ممكن لازم لازم
""".split())

_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ف", "ب", "ك", "ل")
_SUFFIXES = ("ها", "هم", "هن", "كم", "نا", "ات", "ون", "ين", "ان", "ية")


def normalize(text: str) -> str:
    """Fold Arabic spelling variants so a search matches how people actually type."""
    text = unicodedata.normalize("NFKC", text)      # presentation forms -> base letters
    text = _TASHKEEL.sub("", text)                  # drop diacritics and tatweel
    text = text.translate(_DIGITS)                  # ٠١٢ -> 012
    text = re.sub("[أإآٱ]", "ا", text)
    text = re.sub("[ىی]", "ي", text)
    text = re.sub("[ةۀ]", "ه", text)
    text = text.replace("ؤ", "و").replace("ئ", "ي")
    text = re.sub(r"[^\w\u0621-\u064A]+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def _stem(word: str) -> str:
    """Very light Arabic stemming: one common prefix, then one common suffix."""
    if len(word) > 4:
        for p in _PREFIXES:
            if word.startswith(p) and len(word) - len(p) >= 3:
                word = word[len(p):]
                break
    if len(word) > 4:
        for s in _SUFFIXES:
            if word.endswith(s) and len(word) - len(s) >= 3:
                word = word[: -len(s)]
                break
    return word


def tokens(text: str) -> list:
    out = []
    for raw in normalize(text).split():
        if len(raw) < 2 or raw in STOPWORDS:
            continue
        out.append(_stem(raw))
    return out


# ---------------------------------------------------------------- PDF -> pages

def ocr_image(png_path: str) -> str:
    """Run Tesseract (Arabic) on one rendered page."""
    import subprocess
    try:
        res = subprocess.run(
            ["tesseract", png_path, "-", "-l", OCR_LANG, "--psm", "3"],
            capture_output=True, text=True, timeout=120,
        )
        return res.stdout if res.returncode == 0 else ""
    except Exception:
        return ""


def clean_page_text(text: str) -> str:
    """Drop OCR debris (stray symbols, digits-only lines, broken short lines)."""
    keep = []
    for line in (text or "").split("\n"):
        s = line.strip()
        if not s:
            continue
        letters = len(re.findall(r"[\u0621-\u064A]", s))
        latin = len(re.findall(r"[A-Za-z]", s))
        if letters == 0 and latin < 3:
            continue
        if len(s) < 40 and letters / max(1, len(s)) < 0.35:
            continue
        keep.append(s)
    return "\n".join(keep)


def _text_layer_is_broken(text: str) -> bool:
    """Some Arabic PDFs glue every word together (no spaces). OCR reads those better."""
    toks = (text or "").split()
    if len(toks) < 25:
        return False
    return sum(len(t) for t in toks) / len(toks) > 12


def read_pdf(path: str, max_pages: int = 0, ocr: bool = True, on_progress=None,
             workers: int = 0, dpi: int = 250):
    """Return {pages: [text], scanned_pages: [n], ocr_used: bool}.

    Pages with a real text layer are read directly. Pages that are just images
    (most Egyptian school books) are rendered and OCR'd in Arabic.
    OCR results are cached per book, so re-opening the same book is instant.
    """
    import hashlib

    if workers <= 0:
        workers = max(1, min(4, os.cpu_count() or 1))
    doc = pymupdf.open(path)
    total = doc.page_count if not max_pages else min(max_pages, doc.page_count)
    texts = []
    for i in range(total):
        try:
            texts.append(doc[i].get_text("text") or "")
        except Exception:
            texts.append("")
    doc.close()

    scanned = [i for i, t in enumerate(texts)
               if len(t.strip()) < MIN_TEXT_CHARS or _text_layer_is_broken(t)]
    scanned_all = list(scanned)
    texts = [clean_page_text(t) for t in texts]
    ocr_used = bool(scanned_all) and ocr

    cache_dir = None
    cached = 0
    if ocr_used:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        cache_dir = os.path.join(OCR_CACHE, h.hexdigest()[:16])
        os.makedirs(cache_dir, exist_ok=True)
        for i in list(scanned):
            cpath = os.path.join(cache_dir, f"{i:05d}.txt")
            if os.path.exists(cpath):
                with open(cpath, encoding="utf-8") as f:
                    texts[i] = f.read()
                scanned.remove(i)
                cached += 1
        if on_progress:
            on_progress(cached, len(scanned_all))

    if scanned and ocr:
        progress = {"done": cached}
        lock = threading.Lock()
        groups = [scanned[i::workers] for i in range(workers)]

        def worker(pages):
            if not pages:
                return
            d = pymupdf.open(path)
            for i in pages:
                png = os.path.join(tmpdir, f"p{i:05d}.png")
                try:
                    d[i].get_pixmap(dpi=dpi).save(png)
                    txt = clean_page_text(ocr_image(png))
                    texts[i] = txt
                    if cache_dir:
                        with open(os.path.join(cache_dir, f"{i:05d}.txt"), "w", encoding="utf-8") as f:
                            f.write(txt)
                except Exception:
                    texts[i] = ""
                finally:
                    if os.path.exists(png):
                        os.remove(png)
                with lock:
                    progress["done"] += 1
                    if on_progress:
                        on_progress(progress["done"], len(scanned_all))
            d.close()

        with tempfile.TemporaryDirectory() as tmpdir:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(worker, groups))

    return {"pages": texts, "scanned_pages": [i + 1 for i in scanned_all], "ocr_used": ocr_used}


# ---------------------------------------------------------------- chunking

_SENT_SPLIT = re.compile(r"(?<=[.!؟?؛:])\s+|\n+")


def split_sentences(text: str) -> list:
    parts = [p.strip() for p in _SENT_SPLIT.split(text or "")]
    return [p for p in parts if len(p) > 1]


def chunk_pages(pages: list) -> list:
    """Split each page into overlapping sentence chunks that keep their page number."""
    chunks = []
    for page_no, text in enumerate(pages, start=1):
        sents = split_sentences(text)
        if not sents:
            continue
        buf, size = [], 0
        for s in sents:
            buf.append(s)
            size += len(s)
            if size >= CHUNK_CHARS:
                chunks.append({"page": page_no, "text": " ".join(buf)})
                buf = buf[-CHUNK_OVERLAP:] if CHUNK_OVERLAP else []
                size = sum(len(x) for x in buf)
        if buf and sum(len(x) for x in buf) > 40:
            chunks.append({"page": page_no, "text": " ".join(buf)})
    return chunks


# ---------------------------------------------------------------- retrieval

class BookIndex:
    """Small BM25 index over chunks. Good enough for one book, zero dependencies."""

    k1 = 1.5
    b = 0.75

    def __init__(self, chunks: list):
        self.chunks = chunks
        self.tfs = []
        self.lens = []
        df = Counter()
        for c in chunks:
            toks = tokens(c["text"])
            c["_norm"] = normalize(c["text"])
            tf = Counter(toks)
            self.tfs.append(tf)
            self.lens.append(len(toks))
            df.update(tf.keys())
        self.df = df
        self.N = max(1, len(chunks))
        self.avgdl = (sum(self.lens) / self.N) or 1.0

    def _idf(self, term):
        n = self.df.get(term, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def search(self, query: str, k: int = 6) -> list:
        q_terms = tokens(query)
        if not q_terms:
            return []
        q_uniq = list(dict.fromkeys(q_terms))
        phrase = normalize(query)
        scores = []
        for i, tf in enumerate(self.tfs):
            s = 0.0
            for t in q_uniq:
                f = tf.get(t, 0)
                if not f:
                    continue
                idf = self._idf(t)
                dl = self.lens[i] or 1
                s += idf * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if s <= 0:
                continue
            if len(phrase) > 3 and phrase in self.chunks[i]["_norm"]:
                s *= 1.35                      # exact phrase bonus
            scores.append((s, i))
        scores.sort(reverse=True)
        return [(s, self.chunks[i]) for s, i in scores[:k]]


def coverage(query: str, chunk_text: str) -> float:
    q = set(tokens(query))
    if not q:
        return 0.0
    return len(q & set(tokens(chunk_text))) / len(q)


# ---------------------------------------------------------------- answering

def is_answerable(query: str, hits: list) -> bool:
    """Guard against answering from a passage that only shares one common word."""
    q = set(tokens(query))
    if not q or not hits:
        return False
    common = q & set(tokens(hits[0][1]["text"]))
    if not common:
        return False
    ratio = len(common) / len(q)
    return (len(common) >= 2 and ratio >= 0.34) or (len(common) == 1 and ratio >= 0.5)


def passages_for_prompt(hits: list, limit: int = 5) -> str:
    blocks = []
    for _, ch in hits[:limit]:
        blocks.append(f"[ص {ch['page']}]\n{ch['text'].strip()}")
    return "\n\n".join(blocks)


def citations_from_answer(answer: str) -> list:
    pages = []
    for m in re.finditer(r"\[\s*ص\.?\s*(\d+)\s*\]|صفحة\s*(\d+)", answer):
        p = int(m.group(1) or m.group(2))
        if p not in pages:
            pages.append(p)
    return pages


def extractive_answer(query: str, hits: list) -> dict:
    """No-LLM fallback: quote the sentences from the book that best match the question."""
    q = set(tokens(query))
    picked, seen = [], set()
    for rank, (_, ch) in enumerate(hits[:3]):
        for s in split_sentences(ch["text"]):
            st = set(tokens(s))
            if not st or len(s) < 35:
                continue
            overlap = len(q & st)
            if overlap == 0:
                continue
            key = normalize(s)[:50]
            if key in seen:
                continue
            seen.add(key)
            # more query terms is better; very long sentences are penalised a little
            score = overlap * 2 + min(len(s), 220) / 220 - rank * 0.4
            picked.append((score, s, ch["page"]))
    picked.sort(key=lambda x: -x[0])
    chosen = picked[:3]
    if not chosen:
        return {"answer": "", "pages": []}
    body = " ".join(f"{s.strip()} [ص {p}]" for _, s, p in chosen)
    pages = []
    for _, _, p in chosen:
        if p not in pages:
            pages.append(p)
    return {"answer": body, "pages": pages}


def confidence_label(top_score: float, cov: float) -> str:
    if top_score <= 0 or cov < 0.2:
        return "ضعيف"
    if cov >= 0.6:
        return "عالي"
    return "متوسط"
