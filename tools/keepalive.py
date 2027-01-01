"""بيفضّل تطبيق Streamlit صاحي (بيشتغل من GitHub Actions).

Streamlit Community Cloud بينيم التطبيق بعد ١٢ ساعة من غير زيارات، ومفيش إعداد
«دايم صاحي» في الخطة المجانية. السكربت ده بيفتح التطبيق بمتصفح حقيقي، فبيعمل
زيارة حقيقية، ولو لقى التطبيق نايم بيدوس زرار «Yes, get this app back up!».
"""

import os
import sys

APP_URL = os.environ.get("APP_URL", "https://ask-your-book-rosksutob4hiv73xqqxyev.streamlit.app/")
WAKE_LABELS = ("Yes, get this app back up", "get this app back up")
AWAKE_MARKERS = ("ارفع كتاب", "اسأل كتابك", "Ask Your Book")


def page_text(page) -> str:
    """Streamlit بيرسم التطبيق جوه iframe، فلازم نقرى نص كل الفريمات مش الصفحة الكبيرة بس."""
    chunks = []
    for frame in page.frames:
        try:
            chunks.append(frame.inner_text("body"))
        except Exception:
            continue
    return "\n".join(chunks)


def main() -> int:
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:                     # pragma: no cover
        print("playwright مش متسطّب:", exc)
        return 1

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1200, "height": 900})
        try:
            page.goto(APP_URL, wait_until="domcontentloaded", timeout=120_000)
        except Exception as exc:
            print("الصفحة مفتحتش:", exc)

        # التطبيق النايم بيقعد دقيقة أو أكتر وهو بيصحى، فبنستنى ونحاول كذا مرة
        for attempt in range(20):
            page.wait_for_timeout(6000)
            text = page_text(page)
            if any(marker in text for marker in AWAKE_MARKERS):
                print(f"التطبيق صاحي (محاولة {attempt + 1})")
                browser.close()
                return 0
            for label in WAKE_LABELS:
                button = page.get_by_role("button", name=label)
                if button.count():
                    print("التطبيق نايم — بدوس زرار الإيقاظ")
                    try:
                        button.first.click(timeout=10_000)
                    except Exception as exc:
                        print("دوس الزرار فشل:", exc)
                    break

        print("التطبيق مردّش في الوقت المتوقع")
        try:
            page.screenshot(path="keepalive_failure.png")
        except Exception:
            pass
        browser.close()
        return 1


if __name__ == "__main__":
    sys.exit(main())
