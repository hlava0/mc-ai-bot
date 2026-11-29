#!/usr/bin/env python3
"""Ingests all Markdown knowledge guides in ./knowledge-base into bot-manager."""

import json
import pathlib
import sys
import urllib.error
import urllib.request

BASE_URL = "http://127.0.0.1:8787"
KB_DIR = pathlib.Path(__file__).resolve().parent


def parse_frontmatter(raw: str, fallback_title: str):
    title = fallback_title
    tags = []
    body = raw
    if raw.startswith("---\n"):
        parts = raw.split("\n---\n", 1)
        if len(parts) == 2:
            header, body = parts
            for line in header.splitlines()[1:]:
                if line.startswith("title:"):
                    title = line.split(":", 1)[1].strip()
                elif line.startswith("tags:"):
                    raw_tags = line.split(":", 1)[1].strip()
                    tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
    return title, tags, body.strip()


def request_json(method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    try:
        health = request_json("GET", "/api/health")
        print(f"Connected to {health['service']} (protocol v{health['protocol_version']})")
    except Exception as exc:
        print(f"ERROR: bot-manager unreachable at {BASE_URL}: {exc}", file=sys.stderr)
        return 1

    existing = {doc["title"]: doc["doc_id"] for doc in request_json("GET", "/api/knowledge")}

    md_files = sorted(KB_DIR.glob("*.md"))
    if not md_files:
        print("No .md files found to ingest.")
        return 1

    ingested = 0
    total_chunks = 0
    for path in md_files:
        raw = path.read_text(encoding="utf-8")
        title, tags, body = parse_frontmatter(raw, path.stem)
        if title in existing:
            request_json("DELETE", f"/api/knowledge/{existing[title]}")
        res = request_json(
            "POST",
            "/api/knowledge",
            {
                "title": title,
                "content": body,
                "tags": tags,
                "push_to_bot_ids": ["*"],
            },
        )
        chunks = res.get("chunk_count", 0)
        ingested += 1
        total_chunks += chunks
        print(f"  [+] {title} -> doc_id={res['doc_id']} ({chunks} chunks)")

    print(f"\nDone: ingested {ingested} guides ({total_chunks} total chunks) into bot-manager.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
