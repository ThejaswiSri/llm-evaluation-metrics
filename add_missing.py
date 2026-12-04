"""Lets you type the altered texts that the modifier model refused to write.
Run:  python add_missing.py
For each missing text it shows the question and the original answer, then waits for you to type
the altered version on ONE line and press Enter. Press Enter on an empty line to skip one.
Afterwards run:  python run.py judge
"""
import json
from pathlib import Path

D = Path("data")
VERSIONS = ["paraphrase", "humanized", "minor_error", "info_removal", "major_error"]
HOW = {
    "paraphrase": "same meaning and facts as the original, but different wording",
    "humanized": "same meaning, written in a casual everyday human style",
    "minor_error": "almost identical, but ONE small detail changed so it becomes wrong",
    "info_removal": "the key information removed (incomplete), but nothing false added",
    "major_error": "completely wrong: the main claim is false or the opposite of the truth",
}

qs = {q["qid"]: q for q in (json.loads(l) for l in open(D / "questions.jsonl", encoding="utf-8"))}
rows = [json.loads(l) for l in open(D / "texts.jsonl", encoding="utf-8")]
have = {(r["qid"], r["tier"], r["version"]) for r in rows}
origs = {(r["qid"], r["tier"]): r["text"] for r in rows if r["version"] == "original"}

missing = [(q, t, v) for (q, t) in origs for v in VERSIONS if (q, t, v) not in have]
print(f"{len(missing)} texts are missing.\n")

for i, (q, t, v) in enumerate(sorted(missing), 1):
    print("=" * 70)
    print(f"[{i}/{len(missing)}]  level: {t}   question id: {q}   version: {v}")
    print("QUESTION :", qs[q]["question"])
    print("ORIGINAL :", origs[(q, t)])
    print("WRITE    :", HOW[v])
    text = input("YOUR TEXT (one line, Enter to skip): ").strip()
    if not text:
        print("skipped\n")
        continue
    with open(D / "texts.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"qid": q, "tier": t, "version": v, "text": text}, ensure_ascii=False) + "\n")
    print("saved\n")

print("Done. Now run:  python run.py judge")
