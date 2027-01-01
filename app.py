"""اسأل كتابك — نسخة Streamlit (للنشر على Streamlit Community Cloud، من غير كارت).

نفس المحرك اللي في rag.py و providers.py، والواجهة هنا Streamlit.
التشغيل محليًا:  streamlit run app.py
"""

import os
import tempfile

import pymupdf
import streamlit as st

import providers
import rag

st.set_page_config(page_title="اسأل كتابك", page_icon="📖", layout="centered")

CSS = """
<style>
  .stApp { direction: rtl; }
  html, body, [class*="css"] { font-family: "Noto Sans Arabic", "Cairo", Tahoma, sans-serif; }
  .answer { background: #fff; border: 1px solid #e6e0d5; border-right: 4px solid #0f766e;
            border-radius: 14px; padding: 16px 18px; font-size: 17px; line-height: 1.95; }
  .pill { display:inline-block; background:#f2f5f3; border:1px solid #e4e9e6; border-radius:999px;
          padding:2px 10px; font-size:12.5px; color:#4b5751; margin-left:6px; }
  .pg { background:#e6f4f1; color:#0f766e; border-radius:7px; padding:1px 7px; font-weight:700; font-size:13px; }
  .banner { background:#fdf3e3; border:1px solid #f0dfc0; color:#7a5518; border-radius:12px;
            padding:10px 14px; font-size:13.5px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

SYSTEM_PROMPT = """انت مساعد مصري بيساعد طالب يذاكر من كتابه.

قواعد لازم تلتزم بيها حرفيًا:
1) جاوب من المقاطع اللي هتوصلك بس. ممنوع تجيب معلومة من برة الكتاب، وممنوع تألف.
2) لو المقاطع بتتكلم عن الموضوع، جاوب منها حتى لو النص فيه تشويه من OCR — افهم المقصود وصيغه.
   ومتكتبش "مش لاقي الجواب ده في الكتاب" غير لو المقاطع ملهاش علاقة بالسؤال خالص.
3) بعد كل معلومة تحط رقم الصفحة اللي جبتها منها كده: [ص 12] — بأرقام إنجليزية.
4) اتكلم عربي مصري بسيط. خليك مختصر: من جملتين لأربع جمل.
5) متقولش "حسب المقاطع" ولا تشرح خطواتك. ادخل في الجواب على طول.
6) لو فيه معادلة، اكتبها بسطر بسيط بحروف عادية (مثال: شدة التيار = فرق الجهد ÷ المقاومة).
   ممنوع خالص تستخدم LaTeX أو علامة $ أو أوامر زي \frac — الطالب بيقرا الجواب كنص عادي."""

st.title("اسأل كتابك")
st.caption("ارفع كتابك، اسأل بالعربي — والجواب من جوه الكتاب، وبصفحته.")

provider = providers.available()
if provider == "none":
    st.markdown(
        '<div class="banner">وضع «بحث نصي»: مفيش موديل لغوي متظبط دلوقتي، '
        'فالجواب بيجي اقتباس مباشر من الكتاب مع رقم الصفحة.</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(f'<div class="banner">AI شغال · {provider}</div>', unsafe_allow_html=True)
# (banner logic v2)


# ------------------------------------------------------------------ رفع الكتاب
with st.form("upload", clear_on_submit=False):
    file = st.file_uploader("ارفع كتاب PDF (منهج، ملزمة، أو أي كتاب عربي)", type=["pdf"])
    col1, col2 = st.columns(2)
    with col1:
        max_pages = st.selectbox("اقرأ", [25, 60, 0],
                                 format_func=lambda v: {25: "أول ٢٥ صفحة (أسرع)",
                                                        60: "أول ٦٠ صفحة",
                                                        0: "كل الكتاب (أبطأ)"}[v])
    with col2:
        use_ocr = st.checkbox("OCR للصفحات الممسوحة", value=True)
    submitted = st.form_submit_button("اقرأ الكتاب")

if submitted and file is not None:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "book.pdf")
        with open(path, "wb") as f:
            f.write(file.getbuffer())
        # OCR runs in worker threads, and Streamlit widgets can only be touched from the
        # script thread, so we show a spinner instead of a progress callback.
        with st.spinner("بقرأ الكتاب وأعمل OCR للصفحات الممسوحة… ممكن ياخد دقيقة أو دقيقتين"):
            result = rag.read_pdf(path, max_pages=max_pages, ocr=use_ocr)
        chunks = rag.chunk_pages(result["pages"])
        if not chunks:
            st.error("مفيش نص اتقرأ من الكتاب ده.")
        else:
            st.session_state.doc = {
                "index": rag.BookIndex(chunks),
                "pages": result["pages"],
                "pdf": path,
                "meta": {
                    "name": file.name,
                    "pages": len(result["pages"]),
                    "chunks": len(chunks),
                    "ocr_pages": len(result["scanned_pages"]),
                },
            }
            # نسخة لكل جلسة بره المجلد المؤقت عشان صور الصفحات — التطبيق عام،
            # ومفيش ملف مشترك بين مستخدمين
            fd, keep = tempfile.mkstemp(prefix="ayb_book_", suffix=".pdf")
            with os.fdopen(fd, "wb") as dst, open(path, "rb") as src:
                dst.write(src.read())
            st.session_state.doc["pdf"] = keep
            st.success("الكتاب جاهز — اسأل براحتك.")


# ------------------------------------------------------------------ السؤال
doc = st.session_state.get("doc")
if doc:
    meta = doc["meta"]
    st.markdown(
        f"**{meta['name']}** · {meta['pages']} صفحة · {meta['chunks']} مقطع"
        + (f" · OCR على {meta['ocr_pages']} صفحة" if meta["ocr_pages"] else "")
    )

    question = st.text_input("سؤالك", placeholder="مثال: إزاي نحسب المقاومة المكافئة؟")
    if question:
        hits = doc["index"].search(question, k=6)
        if not hits or not rag.is_answerable(question, hits):
            st.info("مش لاقي الجواب ده في الكتاب اللي رفعته. جرّب صيغة تانية.")
        else:
            passages = [{"page": ch["page"], "text": ch["text"].strip()} for _, ch in hits[:4]]
            answer, mode, sentences = None, "extractive", []
            if provider != "none":
                with st.spinner("بفكر…"):
                    try:
                        out = providers.ask(
                            SYSTEM_PROMPT,
                            "المقاطع من الكتاب:\n\n"
                            + rag.passages_for_prompt(hits, limit=5)
                            + f"\n\nالسؤال: {question}",
                        )
                        answer, mode = out["text"].strip(), "llm"
                    except Exception as e:
                        st.warning(f"خدمة الـAI مش متاحة دلوقتي ({str(e)[:120]}). دي أقرب جمل من الكتاب.")
            if not answer:
                ex = rag.extractive_answer(question, hits)
                sentences = ex.get("sentences") or []
                answer = ex["answer"] or "لقيت مقاطع قريبة، بس مفيش جواب مباشر."
                mode = "extractive"

            import html as _html
            import re

            def _with_page_chips(text):
                # نص الكتاب خارجي، فبنهرّبه قبل ما ندخله HTML
                text = _html.escape(text, quote=False)
                return re.sub(r"\[\s*ص\.?\s*(\d+)\s*\]",
                              r'<span class="pg">ص \1</span>', text)

            if mode == "extractive" and sentences:
                # جملة في كل سطر، ومعاها صفحتها: أسهل في القراءة من كتلة واحدة
                body = "<br>".join(
                    _with_page_chips(f"{s['text']} [ص {s['page']}]") for s in sentences
                )
            else:
                body = _with_page_chips(answer)
            st.markdown(f'<div class="answer">{body}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<span class="pill">{"AI" if mode == "llm" else "بحث نصي في الكتاب"}</span>',
                unsafe_allow_html=True,
            )

            with st.expander(f"المقاطع اللي الجواب اتبنى عليها ({len(passages)})"):
                pdf = pymupdf.open(doc["pdf"])
                for p in passages:
                    st.markdown(f"**ص {p['page']}** — {p['text'][:420]}…")
                    try:
                        png = pdf[p["page"] - 1].get_pixmap(dpi=100).tobytes("png")
                        st.image(png, width=260)
                    except Exception:
                        pass
                pdf.close()
else:
    st.stop()
