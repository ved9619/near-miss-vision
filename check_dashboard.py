"""Optional Chrome checks against a generated report, from disk and localhost."""
import csv
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from threading import Thread

from playwright.sync_api import sync_playwright


def download(page, selector, path):
    with page.expect_download() as pending:
        page.locator(selector).click()
    file = pending.value
    assert file.suggested_filename == path.name
    assert file.path().read_bytes() == path.read_bytes()


def check(browser, root, url):
    page = browser.new_page()
    page.set_default_timeout(8000)
    errors = []
    page.on('pageerror', lambda error: errors.append(error))
    page.goto(url)
    with (root/'events.csv').open() as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: -int(r['priority']))
    items = page.locator('#list button')
    assert items.count() == len(rows)
    player = page.locator('#player')
    for rank, row in enumerate(rows, 1):
        items.nth(rank-1).click()
        page.wait_for_function('!document.querySelector("#peak").disabled')
        player.evaluate('v => {v.muted=true;return v.play()}')
        page.wait_for_function('document.querySelector("#player").currentTime > 0.03')
        page.select_option('#speed', '0.5')
        assert player.evaluate('v=>v.playbackRate') == .5
        page.click('#peak')
        expected = float(row['peak_s']) - max(0, float(row['start_s'])-1)
        assert player.evaluate('v=>v.paused')
        assert abs(player.evaluate('v=>v.currentTime')-expected) < .1
        download(page, '#clip', root/f'event-{rank:03}.mp4')
    page.select_option('#sort', index=1)
    if rows:
        earliest = min(rows, key=lambda r:float(r['start_s']))
        assert earliest['first'] in items.first.inner_text()
    page.check('#repeat')
    count = sum(int(r['hit_frames']) > 1 for r in rows)
    assert items.count() == count
    assert player.is_visible() == bool(count)
    download(page, '#csv', root/'events.csv')
    page.click('summary')
    page.locator('details video').evaluate('v=>{v.muted=true;return v.play()}')
    page.wait_for_function('document.querySelector("details video").currentTime > 0.03')
    page.set_viewport_size({'width': 375, 'height': 812})
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    assert not errors, errors
    print('Passed', url)
    page.close()


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve(strict=True)
    handler = partial(SimpleHTTPRequestHandler, directory=str(root))
    with sync_playwright() as pw, ThreadingHTTPServer(('127.0.0.1', 0), handler) as server:
        browser = pw.chromium.launch(channel='chrome')
        check(browser, root, (root/'index.html').as_uri())
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            check(browser, root, f'http://127.0.0.1:{server.server_port}/')
        finally:
            server.shutdown()
            browser.close()
