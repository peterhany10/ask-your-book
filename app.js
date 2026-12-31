// اسأل كتابك — front-end
const $ = (s) => document.querySelector(s);
let docId = null;
let polling = null;

const arNum = (n) => String(n).replace(/\d/g, (d) => "٠١٢٣٤٥٦٧٨٩"[d]);

// ---------------------------------------------------------------- bootstrap
fetch("/api/health").then((r) => r.json()).then((h) => {
  const b = $("#badge-llm");
  if (h.llm === "none") {
    b.textContent = "بحث نصي (من غير AI)";
    b.className = "badge off";
  } else {
    const names = { gemini: "Gemini", pollinations: "AI مجاني", "openai-compatible": "AI" };
    b.textContent = "AI: " + (names[h.llm] || h.llm);
    b.className = "badge on";
  }
  if (h.demo_banner) {
    const el = $("#demo-banner");
    el.textContent = h.demo_banner;
    el.classList.remove("hidden");
  }
  const chips = $("#chips");
  (h.suggested || []).forEach((q) => {
    const el = document.createElement("button");
    el.className = "chip";
    el.textContent = q;
    el.onclick = () => { $("#question").value = q; ask(); };
    chips.appendChild(el);
  });
});

// ---------------------------------------------------------------- upload
$("#pick").onclick = () => $("#file").click();
$("#drop").onclick = (e) => { if (e.target.tagName !== "BUTTON") $("#file").click(); };
$("#file").onchange = (e) => { if (e.target.files[0]) upload(e.target.files[0]); };
["dragover", "dragenter"].forEach((ev) => $("#drop").addEventListener(ev, (e) => {
  e.preventDefault(); $("#drop").classList.add("hot");
}));
["dragleave", "drop"].forEach((ev) => $("#drop").addEventListener(ev, (e) => {
  e.preventDefault(); $("#drop").classList.remove("hot");
}));
$("#drop").addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (f) upload(f);
});
$("#reset").onclick = () => location.reload();

function upload(file) {
  if (!file.name.toLowerCase().endsWith(".pdf")) {
    alert("لازم ملف PDF");
    return;
  }
  $("#drop").classList.add("hidden");
  $("#progress").classList.remove("hidden");
  $("#progress-text").textContent = "برفع الملف…";

  const maxPages = $("#maxpages").value;
  const ocr = $("#ocr").checked ? "1" : "0";
  const url = `/api/upload?name=${encodeURIComponent(file.name)}&max_pages=${maxPages}&ocr=${ocr}`;

  const xhr = new XMLHttpRequest();
  xhr.open("POST", url);
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) {
      const pct = Math.round((e.loaded / e.total) * 100);
      $("#bar-fill").style.width = Math.max(4, pct * 0.25) + "%";
      $("#progress-text").textContent = `برفع الملف… ${arNum(pct)}٪`;
    }
  };
  xhr.onload = () => {
    if (xhr.status !== 200) { fail("مش قادر أرفع الملف"); return; }
    docId = JSON.parse(xhr.responseText).doc_id;
    poll();
  };
  xhr.onerror = () => fail("الرفع فشل — جرّب تاني");
  xhr.send(file);
}

function poll() {
  clearInterval(polling);
  polling = setInterval(async () => {
    const s = await (await fetch(`/api/status?doc_id=${docId}`)).json();
    if (s.state === "processing") {
      if (s.phase === "extract" && s.ocr_total) {
        const pct = 25 + Math.round((s.ocr_done / s.ocr_total) * 60);
        $("#bar-fill").style.width = pct + "%";
        $("#progress-text").textContent =
          `بقفل الصفحات الممسوحة بالـOCR… ${arNum(s.ocr_done)} من ${arNum(s.ocr_total)}`;
      } else {
        $("#bar-fill").style.width = "30%";
        $("#progress-text").textContent = "بقفل الكتاب وبجهّز الفهرس…";
      }
      return;
    }
    clearInterval(polling);
    if (s.state === "error") { fail(s.error || "حصلت مشكلة في قراءة الكتاب"); return; }
    $("#bar-fill").style.width = "100%";
    showBook(s.meta);
  }, 700);
}

function showBook(meta) {
  $("#progress").classList.add("hidden");
  $("#book").classList.remove("hidden");
  $("#ask-card").classList.remove("hidden");
  $("#book-name").textContent = meta.name;
  const bits = [
    `${arNum(meta.pages)} صفحة`,
    `${arNum(meta.chunks)} مقطع`,
  ];
  if (meta.ocr_used) bits.push(`OCR على ${arNum(meta.scanned_pages)} صفحة`);
  $("#book-meta").textContent = bits.join(" · ");
  $("#question").focus();
}

function fail(msg) {
  clearInterval(polling);
  $("#progress-text").textContent = "⚠ " + msg;
  $("#bar-fill").style.width = "100%";
  $("#bar-fill").style.background = "#c2410c";
}

// ---------------------------------------------------------------- ask
$("#send").onclick = ask;
$("#question").addEventListener("keydown", (e) => { if (e.key === "Enter") ask(); });

async function ask() {
  const q = $("#question").value.trim();
  if (!q || !docId) return;
  $("#question").value = "";

  const wrap = document.createElement("div");
  wrap.className = "qa";
  wrap.innerHTML = `
    <div class="q-row"><span class="q-bubble"></span></div>
    <div class="a-card">
      <div class="thinking"><span class="dot"></span><span class="dot"></span><span class="dot"></span>
        <span>بدوّر في الكتاب…</span></div>
    </div>`;
  wrap.querySelector(".q-bubble").textContent = q;
  $("#answers").prepend(wrap);
  const card = wrap.querySelector(".a-card");

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ doc_id: docId, question: q, mode: "auto" }),
    });
    const data = await res.json();
    if (data.error) {
      card.innerHTML = `<p class="a-body">⚠ ${escapeHtml(data.error)}</p>`;
      return;
    }
    render(card, data);
  } catch (e) {
    card.innerHTML = `<p class="a-body">⚠ حصلت مشكلة في الاتصال</p>`;
  }
}

function render(card, data) {
  const body = escapeHtml(data.answer || "").replace(
    /\[?\s*ص\.?\s*(\d+)\s*\]?|صفحة\s*(\d+)/g,
    (m, a, b) => `<span class="pg" data-page="${a || b}">ص ${arNum(a || b)}</span>`
  );

  const conf = data.confidence || "";
  const modeLabel = data.mode === "llm"
    ? `AI · ${data.provider || ""}`
    : "بحث نصي في الكتاب";

  const sources = (data.passages || []).slice(0, 3).map((p) => `
    <div class="src">
      <div class="src-text"><b>ص ${arNum(p.page)}</b> — ${escapeHtml(p.text.slice(0, 420))}…</div>
      <img src="/api/page?doc_id=${docId}&page=${p.page}" data-page="${p.page}" alt="صفحة ${p.page}">
    </div>`).join("");

  card.innerHTML = `
    <div class="a-body">${body}</div>
    ${data.note ? `<p class="a-note">${escapeHtml(data.note)}</p>` : ""}
    <div class="a-foot">
      <span class="pill">${modeLabel}</span>
      ${data.pages && data.pages.length ? `<span class="pill">الصفحات: ${data.pages.map(arNum).join(" · ")}</span>` : ""}
      ${conf ? `<span class="pill">ثقة: ${conf}</span>` : ""}
      ${data.took_ms ? `<span>${(data.took_ms / 1000).toFixed(1)} ث</span>` : ""}
    </div>
    ${sources ? `<details class="sources"><summary>شوف المقاطع اللي الجواب اتبنى عليها (${arNum((data.passages || []).length)})</summary>${sources}</details>` : ""}
  `;

  card.querySelectorAll("img[data-page]").forEach((img) => {
    img.onclick = () => openLightbox(img.src);
  });
  card.querySelectorAll(".pg").forEach((el) => {
    el.onclick = () => openLightbox(`/api/page?doc_id=${docId}&page=${el.dataset.page}`);
  });
}

function openLightbox(src) {
  const lb = document.createElement("div");
  lb.className = "lightbox";
  lb.innerHTML = `<img src="${src}" alt="">`;
  lb.onclick = () => lb.remove();
  document.body.appendChild(lb);
}

function escapeHtml(s) {
  return (s || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
