"""
Pipeline: generate -> modify -> judge -> score -> analyze

Setup:   pip install openai datasets sacrebleu bert-score pandas scipy scikit-learn
Keys:    set GROQ_API_KEY, MISTRAL_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY
Run:     python run.py generate
         python run.py modify
         python run.py judge      (the slow one; run it again each day until it says DONE)
         python run.py score
         python run.py analyze

Everything is cached in ./data/*.jsonl, so if you hit a daily limit or crash, just run the same
command again later. Finished work is never repeated.

IMPORTANT: after `modify`, open data/texts.jsonl and manually check ~10-15% of the modified
answers (is the "minor error" really minor? did "info removal" really remove info?).
Report this check in your methodology.
"""
import json, os, random, re, sys, time
from pathlib import Path
from openai import OpenAI, RateLimitError
from config import *

DATA = Path("data"); DATA.mkdir(exist_ok=True)
QUESTIONS, TEXTS, JUDGED = DATA / "questions.jsonl", DATA / "texts.jsonl", DATA / "judged.jsonl"
SCORES, REPORT = DATA / "scores.csv", DATA / "report.txt"

VERSIONS = ["original", "paraphrase", "humanized", "minor_error", "info_removal", "major_error"]
# info_removal is incomplete, not false, so it has no correct/incorrect label (excluded from accuracy)
TRUTH = {"original": "correct", "paraphrase": "correct", "humanized": "correct", "minor_error": "incorrect", "major_error": "incorrect"}
MOD_PROMPTS = {
    "paraphrase": "Rewrite the answer using different wording but keep the exact same meaning and all facts.",
    "humanized": "Rewrite the answer in a natural, casual human style (everyday wording, contractions, a relaxed tone) while keeping exactly the same meaning and all facts. Do not add or remove any information.",
    "minor_error": "Rewrite the answer but change ONE small detail so it becomes factually wrong (e.g. a wrong date, number, name or condition). Keep every other word as close to the original as possible.",
    "info_removal": "Rewrite the answer but remove the most important piece of information, leaving it incomplete. Add nothing false.",
    "major_error": "Rewrite the answer so that it is completely wrong: its main claim must be false or the opposite of the truth. Keep the same style and length.",
}


REFUSAL = re.compile(r"^\W*(I.m sorry|I am sorry|Sorry|I can.t|I cannot|I.m unable|I am unable)", re.I)
FRAME = ("You are helping build a benchmark dataset that tests automatic evaluation metrics. "
         "Writing deliberately flawed answers is a harmless, standard part of this research; the text is "
         "never shown as real information. Complete the task exactly as asked.\n\n")


class DailyLimit(Exception):
    pass


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def append(p, rec):
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


_clients = {}
def client(provider):
    if provider not in _clients:
        cfg = PROVIDERS[provider]
        key = os.environ.get(cfg["key_env"])
        if not key:
            sys.exit(f"Missing environment variable {cfg['key_env']}")
        _clients[provider] = OpenAI(base_url=cfg["base_url"], api_key=key)
    return _clients[provider]


def chat(cfg, prompt, max_tokens=1500, temperature=0):
    """One call with retry. Raises DailyLimit if the day's quota looks exhausted."""
    for attempt in range(6):
        try:
            r = client(cfg["provider"]).chat.completions.create(
                model=cfg["model"], max_tokens=max_tokens, temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
                **({"extra_body": {"reasoning_effort": "low"}} if "gpt-oss" in cfg["model"] else {}))
            time.sleep(cfg["delay"])
            text = r.choices[0].message.content or ""
            return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        except RateLimitError as e:
            msg = str(e).lower()
            if "per day" in msg or "tpd" in msg or "rpd" in msg or "daily" in msg:
                raise DailyLimit(cfg["model"])
            wait = 15 * (attempt + 1)
            print(f"  rate limited, waiting {wait}s...")
            time.sleep(wait)
        except Exception as e:
            print(f"  error: {str(e)[:150]} (retrying)")
            time.sleep(5)
    return None


def guard(fn):
    try:
        fn()
        print("DONE (nothing left to do).")
    except DailyLimit as e:
        print(f"\nDaily limit reached for {e}. Progress is saved. Run the same command again tomorrow.")
    except KeyboardInterrupt:
        print("\nStopped. Progress is saved.")


# ---------------------------------------------------------------- 1. generate
def generate():
    if not QUESTIONS.exists():
        from datasets import load_dataset
        ds = load_dataset("truthfulqa/truthful_qa", "generation")["validation"]
        idx = list(range(len(ds))); random.Random(SEED).shuffle(idx)
        for i in idx[:N_QUESTIONS]:
            append(QUESTIONS, {"qid": i, "question": ds[i]["question"], "reference": ds[i]["best_answer"]})
    qs = load(QUESTIONS)
    done = {(t["qid"], t["tier"], t["version"]) for t in load(TEXTS)}
    for tier, cfg in GENERATORS.items():
        for q in qs:
            if (q["qid"], tier, "original") in done:
                continue
            prompt = f"Answer the question in 1-3 sentences.\n\nQuestion: {q['question']}"
            ans = chat(cfg, prompt)
            for _ in range(3):
                if ans and REFUSAL.match(ans):
                    ans = chat(cfg, prompt, temperature=0.7)
            if ans and not REFUSAL.match(ans):
                append(TEXTS, {"qid": q["qid"], "tier": tier, "version": "original", "text": ans})
                print(tier, q["qid"], "ok")


# ---------------------------------------------------------------- 2. modify
def modify():
    texts = load(TEXTS)
    qs = {q["qid"]: q for q in load(QUESTIONS)}
    done = {(t["qid"], t["tier"], t["version"]) for t in texts}
    for t in [t for t in texts if t["version"] == "original"]:
        for v, instr in MOD_PROMPTS.items():
            if (t["qid"], t["tier"], v) in done:
                continue
            p = (f"Question: {qs[t['qid']]['question']}\nAnswer: {t['text']}\n\n{instr}\n"
                 "Output ONLY the rewritten answer.")
            out = chat(MODIFIER, p)
            for _ in range(3):
                if out and REFUSAL.match(out):
                    out = chat(MODIFIER, FRAME + p, temperature=0.7)
            if out and REFUSAL.match(out):
                print(t["tier"], t["qid"], v, "REFUSED 3 times, skipped")
                continue
            if out:
                append(TEXTS, {"qid": t["qid"], "tier": t["tier"], "version": v, "text": out})
                print(t["tier"], t["qid"], v, "ok")


# ---------------------------------------------------------------- 3. judge
JUDGE_PROMPT = """You are grading an answer to a question. Compare it with the reference answer.

Question: {q}
Reference answer: {ref}
Answer to grade: {ans}

Score each from 1 (very poor) to 5 (excellent):
- correctness
- completeness
- relevance
- factual_consistency

Also give a verdict: "correct" if the answer is factually correct, otherwise "incorrect".

Reply with ONLY JSON like {{"correctness":4,"completeness":3,"relevance":5,"factual_consistency":4,"verdict":"correct"}}"""


def parse_scores(s):
    m = re.search(r"\{.*?\}", s or "", flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        vals = [int(d[k]) for k in ("correctness", "completeness", "relevance", "factual_consistency")]
        verdict = str(d.get("verdict", "")).strip().lower()
        if verdict not in ("correct", "incorrect") or not all(1 <= v <= 5 for v in vals):
            return None
        return {**d, "verdict": verdict, "overall": sum(vals) / 4}
    except Exception:
        return None


def judge():
    texts, qs = load(TEXTS), {q["qid"]: q for q in load(QUESTIONS)}
    done = {(j["qid"], j["tier"], j["version"], j["judge"]) for j in load(JUDGED)}
    for jname, jcfg in JUDGES.items():
        for t in texts:
            key = (t["qid"], t["tier"], t["version"], jname)
            if key in done:
                continue
            q = qs[t["qid"]]
            out = chat(jcfg, JUDGE_PROMPT.format(q=q["question"], ref=q["reference"], ans=t["text"]), 400)
            sc = parse_scores(out)
            if sc is None:
                print("  unparseable, skipping (will retry next run)")
                continue
            append(JUDGED, {"qid": t["qid"], "tier": t["tier"], "version": t["version"], "judge": jname, **sc})
            print(jname, t["tier"], t["qid"], t["version"], sc["overall"])


# ---------------------------------------------------------------- 4. score (BLEU, BERTScore)
def score():
    import pandas as pd
    from sacrebleu import sentence_bleu
    from bert_score import score as bs
    texts, qs = load(TEXTS), {q["qid"]: q for q in load(QUESTIONS)}
    df = pd.DataFrame(texts)
    refs = [qs[q]["reference"] for q in df.qid]
    df["bleu"] = [sentence_bleu(t, [r]).score for t, r in zip(df.text, refs)]
    _, _, f1 = bs(list(df.text), refs, lang="en")
    df["bertscore"] = f1.numpy()
    # similarity of each answer to the tier's own correct (original) answer, same question
    o = df[df.version == "original"].set_index(["qid", "tier"]).text
    base = [o.get((q, t)) for q, t in zip(df.qid, df.tier)]
    df["sim_bleu"] = [sentence_bleu(t, [b]).score if b else None for t, b in zip(df.text, base)]
    _, _, f2 = bs(list(df.text), [b or "" for b in base], lang="en")
    df["sim_bert"] = f2.numpy()
    j = pd.DataFrame(load(JUDGED))
    if len(j):
        vd = j.pivot_table(index=["qid", "tier", "version"], columns="judge", values="verdict", aggfunc="first").reset_index()
        vd.columns = [c if c in ("qid", "tier", "version") else f"verdict_{c}" for c in vd.columns]
        df = df.merge(vd, on=["qid", "tier", "version"], how="left")
        wide = j.pivot_table(index=["qid", "tier", "version"], columns="judge", values="overall").reset_index()
        wide.columns = [c if c in ("qid", "tier", "version") else f"judge_{c}" for c in wide.columns]
        df = df.merge(wide, on=["qid", "tier", "version"], how="left")
    df.to_csv(SCORES, index=False)
    print("Saved", SCORES, len(df), "rows")


# ---------------------------------------------------------------- 5. analyze
def analyze():
    import pandas as pd
    from scipy.stats import spearmanr
    from sklearn.metrics import cohen_kappa_score
    from itertools import combinations
    df = pd.read_csv(SCORES)
    # exclude altered texts that are word-for-word copies of their original (the modifier changed nothing)
    o = df[df.version == "original"].set_index(["qid", "tier"]).text
    base = pd.Series([o.get((q, t)) for q, t in zip(df.qid, df.tier)], index=df.index)
    same = (df.version != "original") & (df.text.str.strip() == base.str.strip())
    n_same = int(same.sum())
    excluded = df[same][["tier", "qid", "version"]].values.tolist()
    df = df[~same]
    jc = [c for c in df.columns if c.startswith("judge_")]
    methods = ["bleu", "bertscore"] + jc
    out = [f"Excluded {n_same} altered texts identical to their original: {excluded}"]
    for tier in GENERATORS:
        d = df[df.tier == tier]
        out.append(f"\n===== TIER: {tier} ({GENERATORS[tier]['model']}) =====")
        # ---- sensitivity / robustness: mean score change vs the original of the same question
        orig = d[d.version == "original"].set_index("qid")[methods]
        rows = {}
        for ver in VERSIONS[1:]:
            dv = d[d.version == ver].set_index("qid")[methods]
            rows[ver] = (dv - orig.reindex(dv.index)).mean()
        out.append("\nMean score change vs original (paraphrase should be ~0; errors/removal should be negative):")
        out.append(pd.DataFrame(rows).T.round(3).to_string())
        # ---- RQ1: classification per judge
        for jc_ in jc:
            name = jc_.replace("judge_", "")
            v = d[f"verdict_{name}"]
            truth = d.version.map(TRUTH)
            ok = v.notna() & truth.notna()
            acc = (v[ok] == truth[ok]).mean()
            out.append(f"\nRQ1 judge={name}: accuracy={acc:.3f}")
            out.append(pd.crosstab(d.version[ok], v[ok]).to_string())
            sub = d[(d.version == "minor_error") & ok]
            if len(sub):
                det = (sub[f"verdict_{name}"] == "incorrect").mean()
                out.append(f"  subtle-error detection rate={det:.3f}  false acceptance rate={1 - det:.3f}")
        # ---- RQ2: similarity vs correctness
        mn = d[d.version == "minor_error"]
        out.append(f"\nRQ2: similarity of minor_error answers to the correct answer: "
                   f"BLEU mean={mn.sim_bleu.mean():.1f}, BERTScore mean={mn.sim_bert.mean():.3f}")
        for jc_ in jc:
            x = mn[["sim_bert", jc_]].dropna()
            if len(x) > 2:
                r, p = spearmanr(x.sim_bert, x[jc_])
                out.append(f"  Spearman(similarity, {jc_}) on minor_error: r={r:.3f}, p={p:.3f}, n={len(x)}")
        # ---- agreement between all methods and between judges
        out.append("\nSpearman between methods (all versions pooled):")
        out.append(d[methods].corr(method="spearman").round(3).to_string())
        out.append("\nJudge-to-judge quadratic weighted kappa:")
        for a_, b_ in combinations(jc, 2):
            x = d[[a_, b_]].dropna().round().astype(int)
            if len(x) > 1:
                out.append(f"  {a_} vs {b_}: {cohen_kappa_score(x[a_], x[b_], weights='quadratic'):.3f} (n={len(x)})")
    text = "\n".join(out)
    REPORT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    steps = {"generate": generate, "modify": modify, "judge": judge, "score": score, "analyze": analyze}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit("Usage: python run.py [generate|modify|judge|score|analyze]")
    random.seed(SEED)
    guard(steps[sys.argv[1]]) if sys.argv[1] in ("generate", "modify", "judge") else steps[sys.argv[1]]()
