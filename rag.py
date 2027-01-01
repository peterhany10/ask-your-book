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


_ARABIC_CH = re.compile(r"[\u0621-\u064A]")
_GLUED_ONE = re.compile(r"(?<=[\u0621-\u064A])[\d\u0660-\u0669](?=[\u0621-\u064A])")
_GLUED_RUN = re.compile(r"(?<=[\u0621-\u064A])([\d\u0660-\u0669]{2,})(?=[\u0621-\u064A])")


def repair_glued_digits(text: str) -> str:
    """OCR glues digits into Arabic words ("عند ثبوت0ينص"): drop a lone digit, space out a real number."""
    text = _GLUED_ONE.sub(" ", text)
    return _GLUED_RUN.sub(r" \1 ", text)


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
    return repair_glued_digits("\n".join(keep))


_SYMBOLS = re.compile(r"[\[\]{}|<>_\\/=+*©§~`^\"']")


def trim_noise_runs(sentence: str) -> str:
    """Cut runs of three or more words with no Arabic letters: that is OCR formula debris."""
    out, run = [], []
    for word in sentence.split():
        if _ARABIC_CH.search(word):
            if run:
                if len(run) < 3:
                    out.extend(run)
                run = []
            out.append(word)
        else:
            run.append(word)
    if run and len(run) < 3:
        out.extend(run)
    return " ".join(out)


def noise_ratio(sentence: str) -> float:
    """Share of words that look like OCR debris rather than Arabic prose."""
    words = sentence.split()
    if not words:
        return 1.0
    bad = 0
    for word in words:
        letters = len(_ARABIC_CH.findall(word))
        if letters == 0:
            bad += 1
        elif letters / len(word) < 0.7 or _SYMBOLS.search(word):
            bad += 1
    return bad / len(words)


def sentence_is_noise(sentence: str) -> bool:
    """True for formula debris the OCR mangled ("92 1850 - 85 + 70 + 25"), not real prose."""
    letters = len(_ARABIC_CH.findall(sentence))
    if letters < 15:
        return True
    compact = re.sub(r"\s+", "", sentence)
    if letters / max(1, len(compact)) < 0.55:
        return True
    words = sentence.split()
    if words and sum(1 for w in words if not _ARABIC_CH.search(w)) / len(words) > 0.34:
        return True
    return False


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
    """No-LLM fallback: quote the sentences from the book that best match the question.

    One sentence per page (so a page cannot repeat itself), noise sentences dropped,
    near-duplicates removed, and the best match first.
    """
    q = set(tokens(query))
    picked = []
    seen = []
    for rank, (_, ch) in enumerate(hits[:4]):
        for pos, s in enumerate(split_sentences(ch["text"])):
            s = trim_noise_runs(repair_glued_digits(s.strip()))
            if len(s) < 40 or sentence_is_noise(s):
                continue
            noise = noise_ratio(s)
            if noise > 0.3:
                continue
            overlap = len(q & set(tokens(s)))
            if overlap == 0:
                continue
            key = normalize(s)[:60]
            if any(key[:40] == k[:40] for k in seen):
                continue
            seen.append(key)
            # relevance first, then a clean sentence over a mangled one
            score = overlap * 2 + min(len(s), 220) / 220 - rank * 0.4 - noise * 6
            picked.append((score, ch["page"], pos, s))
    picked.sort(key=lambda x: (-x[0], x[1], x[2]))
    chosen, used_pages = [], set()
    for score, page, pos, s in picked:
        if page in used_pages:
            continue
        used_pages.add(page)
        chosen.append({"text": s, "page": page})
        if len(chosen) == 3:
            break
    if not chosen:
        return {"answer": "", "pages": [], "sentences": []}
    body = " ".join(f"{c['text']} [ص {c['page']}]" for c in chosen)
    return {"answer": body, "pages": [c["page"] for c in chosen], "sentences": chosen}


def confidence_label(top_score: float, cov: float) -> str:
    if top_score <= 0 or cov < 0.2:
        return "ضعيف"
    if cov >= 0.6:
        return "عالي"
    return "متوسط"
