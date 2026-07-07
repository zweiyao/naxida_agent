"""抓取原神「纳西妲」的角色语料。

来源:
  1. Bilibili wiki 纳西妲语音页 (https://wiki.biligame.com/ys/纳西妲语音)
     —— MediaWiki API 取 wikitext，正则抽 {{角色/语音N|...}} 模板
  2. svjack/genshin-impact-character HF dataset
     —— 抽出纳西妲条目作为人设

输出:
  data/persona/nahida/voice_lines.jsonl      每行 {"category": "...", "text": "..."}
  data/persona/nahida/persona.json           {gender, nation, element, identity, traits}
  data/persona/nahida/wikitext.raw.txt       原始 mediawiki 源码，方便后续重抽

用法:
  python scripts/fetch_nahida_corpus.py
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "persona" / "nahida"

WIKI_API = "https://wiki.biligame.com/ys/api.php"
WIKI_PAGE_VOICE = "纳西妲语音"

SVJACK_URL = (
    "https://huggingface.co/datasets/svjack/genshin-impact-character"
    "/resolve/main/genshin_impact_character_setting.json"
)

UA = {"User-Agent": "Mozilla/5.0 (compatible; naxida-agent-corpus-fetcher/1.0)"}

VOICE_TEMPLATE_RE = re.compile(
    r"\{\{(角色/语音\d+)\s*\|([^{}]+?)\}\}", re.DOTALL
)


def _http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_wikitext(page: str) -> str:
    qs = urllib.parse.urlencode(
        {"action": "parse", "page": page, "format": "json", "prop": "wikitext"}
    )
    data = json.loads(_http_get(f"{WIKI_API}?{qs}").decode("utf-8"))
    if "error" in data:
        raise RuntimeError(f"MediaWiki error: {data['error']}")
    return data["parse"]["wikitext"]["*"]


def parse_voice_lines(wikitext: str) -> list[dict]:
    out = []
    for _tpl, body in VOICE_TEMPLATE_RE.findall(wikitext):
        fields = {}
        for kv in body.split("|"):
            kv = kv.strip()
            if "=" not in kv:
                continue
            k, v = kv.split("=", 1)
            fields[k.strip()] = v.strip()
        text = fields.get("语音内容", "").strip()
        if not text:
            continue
        out.append(
            {
                "category": fields.get("语音类型", "").strip(),
                "text": text,
            }
        )
    return out


def fetch_persona() -> dict:
    raw = json.loads(_http_get(SVJACK_URL).decode("utf-8"))
    entry = raw.get("纳西妲", {})
    return {
        "name": "纳西妲",
        "alias": ["小吉祥草王", "Nahida", "布耶尔"],
        "gender": entry.get("性别", ""),
        "nation": entry.get("国籍", ""),
        "element": entry.get("元素力", ""),
        "identity": entry.get("身份", ""),
        "traits": entry.get("性格特征", ""),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Fetching wikitext: {WIKI_PAGE_VOICE}")
    wikitext = fetch_wikitext(WIKI_PAGE_VOICE)
    (OUT_DIR / "wikitext.raw.txt").write_text(wikitext, encoding="utf-8")
    print(f"      saved {len(wikitext)} chars -> wikitext.raw.txt")

    print("[2/3] Parsing voice lines")
    lines = parse_voice_lines(wikitext)
    with (OUT_DIR / "voice_lines.jsonl").open("w", encoding="utf-8") as f:
        for item in lines:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"      extracted {len(lines)} voice lines -> voice_lines.jsonl")

    print("[3/3] Fetching persona from svjack")
    persona = fetch_persona()
    (OUT_DIR / "persona.json").write_text(
        json.dumps(persona, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"      saved persona -> persona.json")

    print()
    print("Done. Output dir:", OUT_DIR)


if __name__ == "__main__":
    main()
