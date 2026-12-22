"""Run against a local instance started without an API key."""

from playwright.sync_api import expect, sync_playwright


def check(browser, width, height):
    page = browser.new_page(viewport={"width": width, "height": height})
    errors, requests = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda req: requests.append(req.url) if req.method == "POST" else None)
    page.goto("http://127.0.0.1:8000/")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.get_by_role("button", name="How Face AI works").click()
    expect(page.get_by_role("log")).to_contain_text("0.79 seconds")
    page.get_by_role("button", name="New chat").click()
    expect(page.get_by_role("log")).to_be_hidden()
    page.get_by_role("link", name="Projects", exact=True).click()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.get_by_role("link", name="Ask about Order Recorder").click()
    draft = page.get_by_label("Your question")
    expect(draft).to_have_value("Tell me about Order Recorder")
    assert len(requests) == 1
    draft.press("Enter")
    expect(page.get_by_role("log")).to_contain_text("installations")
    draft.fill("<b>skills</b>")
    draft.press("Enter")
    expect(page.get_by_role("log")).to_contain_text("PostgreSQL")
    expect(page.locator("#messages b")).to_have_count(0)
    assert len(requests) == 3
    assert not errors, errors
    page.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        chromium = pw.chromium.launch()
        try:
            check(chromium, 1366, 850)
            check(chromium, 390, 844)
        finally:
            chromium.close()
