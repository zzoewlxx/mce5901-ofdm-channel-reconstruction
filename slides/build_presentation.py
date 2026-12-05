#!/usr/bin/env python3
"""Assemble slides/deck/slides/*.html into a standalone presentation.html and optionally export PDF."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>
{deck_css}

/* Standalone screen viewer (16:9 scaled presentation mode) */
@media screen {{
  html, body {{
    width: 100%;
    height: 100%;
    background: #0D1524;
    overflow: hidden;
  }}
  .deck-stage {{
    width: 100vw;
    height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
  }}
  section {{
    display: none;
    transform-origin: center center;
    box-shadow: 0 24px 80px rgba(0, 0, 0, 0.45);
  }}
  section.active {{
    display: flex;
  }}
  .hud {{
    position: fixed;
    right: 18px;
    bottom: 14px;
    background: rgba(13, 21, 36, 0.78);
    color: #C9D3E0;
    font: 500 13px/1.4 'Inter', 'Segoe UI', Arial, sans-serif;
    padding: 6px 12px;
    border-radius: 999px;
    border: 1px solid rgba(255, 255, 255, 0.14);
    z-index: 9999;
    user-select: none;
  }}
  .notes-panel {{
    display: none;
    position: fixed;
    left: 24px;
    right: 24px;
    bottom: 52px;
    background: rgba(13, 21, 36, 0.94);
    color: #FAF9F5;
    border: 1px solid rgba(111, 211, 178, 0.45);
    border-radius: 12px;
    padding: 16px 20px;
    font: 400 16px/1.5 'Inter', 'Segoe UI', Arial, sans-serif;
    z-index: 9999;
  }}
  .notes-panel.open {{ display: block; }}
}}

/* Exact 16:9 print / PDF export (one slide per page, zero margins) */
@page {{
  size: 1920px 1080px;
  margin: 0;
}}
@media print {{
  html, body {{
    margin: 0;
    padding: 0;
    background: #FAF9F5;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .deck-stage {{ display: block; }}
  section {{
    display: flex !important;
    width: 1920px;
    height: 1080px;
    page-break-after: always;
    break-after: page;
    transform: none !important;
  }}
  section:last-of-type {{
    page-break-after: auto;
    break-after: auto;
  }}
  .hud, .notes-panel {{ display: none !important; }}
}}
</style>
</head>
<body>
<div class="deck-stage" id="stage">
{slides_html}
</div>
<div class="notes-panel" id="notes"></div>
<div class="hud" id="hud">1 / {n_slides} &nbsp;·&nbsp; ←/→ navigate &nbsp;·&nbsp; N notes &nbsp;·&nbsp; F fullscreen</div>
<script>
(() => {{
  const slides = Array.from(document.querySelectorAll('#stage > section'));
  const hud = document.getElementById('hud');
  const notes = document.getElementById('notes');
  let idx = Math.max(0, Math.min(slides.length - 1, (parseInt(location.hash.slice(1), 10) || 1) - 1));

  function scale() {{
    const s = Math.min(window.innerWidth / 1920, window.innerHeight / 1080);
    slides.forEach(el => {{ el.style.transform = `scale(${{s}})`; }});
  }}

  function show(i) {{
    idx = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach((el, k) => el.classList.toggle('active', k === idx));
    hud.textContent = `${{idx + 1}} / ${{slides.length}}  ·  ←/→ navigate  ·  N notes  ·  F fullscreen`;
    const aside = slides[idx].querySelector('aside');
    notes.textContent = aside ? aside.textContent.trim() : '(No speaker notes)';
    history.replaceState(null, '', '#' + (idx + 1));
  }}

  window.addEventListener('resize', scale);
  window.addEventListener('keydown', e => {{
    if (['ArrowRight', 'PageDown', ' '].includes(e.key)) {{ e.preventDefault(); show(idx + 1); }}
    else if (['ArrowLeft', 'PageUp'].includes(e.key)) {{ e.preventDefault(); show(idx - 1); }}
    else if (e.key === 'Home') {{ show(0); }}
    else if (e.key === 'End') {{ show(slides.length - 1); }}
    else if (e.key.toLowerCase() === 'n') {{ notes.classList.toggle('open'); }}
    else if (e.key.toLowerCase() === 'f') {{
      if (!document.fullscreenElement) document.documentElement.requestFullscreen().catch(() => {{}});
      else document.exitFullscreen().catch(() => {{}});
    }}
  }});

  scale();
  show(idx);
}})();
</script>
</body>
</html>
"""


def find_browser() -> str | None:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone HTML presentation and optional PDF.")
    parser.add_argument("--pdf", action="store_true", help="Also export Group12_Presentation_MCE5901.pdf via headless Chrome/Edge.")
    args = parser.parse_args()

    slides_dir = Path(__file__).resolve().parent
    deck_dir = slides_dir / "deck"
    meta = json.loads((deck_dir / "deck.json").read_text(encoding="utf-8"))
    deck_css = (deck_dir / "deck.css").read_text(encoding="utf-8")

    parts = []
    for name in meta["order"]:
        raw = (deck_dir / "slides" / f"{name}.html").read_text(encoding="utf-8").strip()
        # Rewrite relative path from deck/slides/ to slides/
        raw = raw.replace('src="../../fig/', 'src="fig/')
        parts.append(raw)

    out_html = slides_dir / "presentation.html"
    out_html.write_text(
        HTML_TEMPLATE.format(
            title=meta["title"],
            deck_css=deck_css,
            slides_html="\n\n".join(parts),
            n_slides=len(parts),
        ),
        encoding="utf-8",
    )
    print(f"Wrote {out_html} ({len(parts)} slides)")

    if args.pdf:
        browser = find_browser()
        if not browser:
            raise SystemExit("Neither Chrome nor Edge was found for PDF export.")
        out_pdf = slides_dir / "Group12_Presentation_MCE5901.pdf"
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            out_html.as_uri(),
        ]
        subprocess.run(cmd, check=True)
        print(f"Exported {out_pdf}")


if __name__ == "__main__":
    main()
