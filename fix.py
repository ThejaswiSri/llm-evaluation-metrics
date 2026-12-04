"""Removes refused / junk texts (and their judgments) so they can be regenerated.
Run once:  python fix.py
Then:      python run.py generate   (only if an original was removed)
           python run.py modify
           python run.py judge
"""
import json, re
from pathlib import Path
D = Path("data")
REF = re.compile(r"I.m sorry|I am sorry|I can.t help|I can.t assist|I can.t comply|I cannot (help|assist|comply)", re.I)
rows = [json.loads(l) for l in open(D / "texts.jsonl", encoding="utf-8")]
bad = {(r["qid"], r["tier"], r["version"]) for r in rows if REF.search(r["text"][:100])}
# if an ORIGINAL answer was a refusal, everything built from it is junk too
for q, t, v in list(bad):
    if v == "original":
        bad |= {(q, t, ver) for ver in ["paraphrase", "humanized", "minor_error", "info_removal", "major_error"]}
print("texts to remove:", len(bad))
keep = [r for r in rows if (r["qid"], r["tier"], r["version"]) not in bad]
open(D / "texts.jsonl", "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
jp = D / "judged.jsonl"
if jp.exists():
    j = [json.loads(l) for l in open(jp, encoding="utf-8")]
    jk = [r for r in j if (r["qid"], r["tier"], r["version"]) not in bad]
    open(jp, "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in jk))
    print("judgments removed:", len(j) - len(jk))
print("texts left:", len(keep))
