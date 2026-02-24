"""
Generate a simple, viewable preview (HTML + optional JSONL) from a pickled list
of LangChain Document objects (e.g. data/processed_docs/clean_docs.pkl).
"""

from __future__ import annotations

import argparse
import html
import json
import pickle
from pathlib import Path
from typing import Any, Iterable


def _escape(s: str) -> str:
    return html.escape(s, quote=False)


def _get_meta(d: Any) -> dict:
    md = getattr(d, "metadata", None)
    return md if isinstance(md, dict) else {}


def _iter_docs(obj: Any) -> Iterable[Any]:
    if isinstance(obj, list):
        return obj
    raise TypeError(f"Expected a list, got: {type(obj)!r}")


def write_jsonl(docs: list[Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for i, d in enumerate(docs):
            md = _get_meta(d)
            record = {
                "idx": i,
                "unique_id": md.get("unique_id"),
                "source": md.get("source"),
                "page": md.get("page"),
                "images_info": md.get("images_info", []),
                "page_content": getattr(d, "page_content", ""),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_html(docs: list[Any], out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    items = []
    for i, d in enumerate(docs):
        md = _get_meta(d)
        content = getattr(d, "page_content", "") or ""
        preview = content[:240].replace("\n", " ").strip()

        # Store a plain-text searchable payload on the card.
        payload = " ".join(
            [
                str(md.get("page", "")),
                str(md.get("unique_id", "")),
                str(md.get("source", "")),
                preview,
            ]
        )

        items.append(
            f"""
            <div class="card" data-payload="{_escape(payload.lower())}">
              <div class="meta">
                <div class="k">#{i}</div>
                <div class="k">page: {md.get("page","")}</div>
                <div class="k">unique_id: <span class="mono">{_escape(str(md.get("unique_id","")))}</span></div>
                <div class="k">images: {len(md.get("images_info") or [])}</div>
              </div>
              <details>
                <summary>{_escape(preview) if preview else "(empty)"}</summary>
                <pre>{_escape(content)}</pre>
              </details>
            </div>
            """.strip()
        )

    items_html = "\n".join(items)

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{_escape(title)}</title>
  <style>
    :root {{
      --bg: #0b1020;
      --panel: #121a33;
      --text: #e9edff;
      --muted: #a6b0d6;
      --border: rgba(255,255,255,0.10);
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      --sans: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji";
    }}
    body {{
      margin: 0;
      font-family: var(--sans);
      background: radial-gradient(1200px 800px at 10% 10%, #18235a 0%, var(--bg) 60%);
      color: var(--text);
    }}
    header {{
      position: sticky;
      top: 0;
      background: rgba(11,16,32,0.75);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border);
      padding: 16px 16px 12px 16px;
      z-index: 10;
    }}
    h1 {{
      margin: 0 0 10px 0;
      font-size: 18px;
      font-weight: 700;
      letter-spacing: 0.2px;
    }}
    .row {{
      display: flex;
      gap: 10px;
      align-items: center;
      flex-wrap: wrap;
    }}
    input {{
      flex: 1;
      min-width: 240px;
      padding: 10px 12px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: rgba(18,26,51,0.8);
      color: var(--text);
      outline: none;
    }}
    .hint {{
      color: var(--muted);
      font-size: 12px;
    }}
    main {{
      padding: 16px;
      max-width: 1100px;
      margin: 0 auto;
    }}
    .card {{
      background: rgba(18,26,51,0.7);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 12px 12px;
      margin: 10px 0;
    }}
    .meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 10px;
      color: var(--muted);
      font-size: 12px;
    }}
    .k {{
      padding: 4px 8px;
      border: 1px solid var(--border);
      border-radius: 999px;
      background: rgba(0,0,0,0.15);
    }}
    .mono {{
      font-family: var(--mono);
      font-size: 11px;
    }}
    details {{
      border-top: 1px solid var(--border);
      padding-top: 10px;
    }}
    summary {{
      cursor: pointer;
      color: var(--text);
      font-size: 13px;
      line-height: 1.35;
      user-select: none;
      list-style: none;
    }}
    summary::-webkit-details-marker {{ display: none; }}
    pre {{
      margin: 10px 0 0 0;
      padding: 12px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: rgba(0,0,0,0.25);
      overflow: auto;
      white-space: pre-wrap;
      line-height: 1.45;
      font-size: 12px;
    }}
    .hidden {{ display: none; }}
  </style>
</head>
<body>
  <header>
    <h1>{_escape(title)} (docs={len(docs)})</h1>
    <div class="row">
      <input id="q" placeholder="Search: keyword / page / unique_id ..." />
      <div class="hint" id="count"></div>
    </div>
  </header>
  <main id="list">
    {items_html}
  </main>
  <script>
    const q = document.getElementById('q');
    const list = document.getElementById('list');
    const count = document.getElementById('count');
    const cards = Array.from(list.querySelectorAll('.card'));
    function applyFilter() {{
      const needle = (q.value || '').trim().toLowerCase();
      let shown = 0;
      for (const c of cards) {{
        const payload = c.getAttribute('data-payload') || '';
        const ok = !needle || payload.includes(needle);
        c.classList.toggle('hidden', !ok);
        if (ok) shown++;
      }}
      count.textContent = `shown ${{shown}}/${{cards.length}}`;
    }}
    q.addEventListener('input', applyFilter);
    applyFilter();
  </script>
</body>
</html>
"""

    out_path.write_text(html_text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        default="data/processed_docs/clean_docs.pkl",
        help="Path to pickle file (list of langchain Document).",
    )
    ap.add_argument(
        "--out-html",
        default="data/processed_docs/clean_docs_preview.html",
        help="Output HTML path.",
    )
    ap.add_argument(
        "--out-jsonl",
        default="",
        help="Optional output JSONL path (empty to skip).",
    )
    args = ap.parse_args()

    in_path = Path(args.input)
    obj = pickle.load(in_path.open("rb"))
    docs = list(_iter_docs(obj))

    write_html(docs, Path(args.out_html), title=str(in_path))
    if args.out_jsonl:
        write_jsonl(docs, Path(args.out_jsonl))

    print(f"Wrote HTML: {args.out_html}")
    if args.out_jsonl:
        print(f"Wrote JSONL: {args.out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
