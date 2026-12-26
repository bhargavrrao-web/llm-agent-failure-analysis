"""Recompute the headline numbers of the study directly from the saved traces.

No GPU, no model and no internet are needed. Run from the repository root:

    python scripts/recompute_results.py

It reads agent_project/traces_*.jsonl and agent_project/replication/traces_rep_*.jsonl, recomputes
accuracy, fixed/broke counts and exact paired p-values, and compares them with the CSV files that the
analysis notebooks produced (summary_table.csv, paired_tests.csv, replication_result.csv).
"""
import json, re, string, sys
from pathlib import Path
from scipy.stats import binomtest
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MAIN, REP = ROOT / "agent_project", ROOT / "agent_project" / "replication"

def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]

def norm_tokens(s):
    s = str(s).lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", s).split()

def lenient_ok(t):
    """Strict match, or a 2+ word answer whose words all occur in the gold answer (a partial name)."""
    if t["correct"]:
        return True
    if t["kind"] != "hotpot" or t["final_answer"] is None:
        return False
    p, g = norm_tokens(t["final_answer"]), norm_tokens(t["gold"])
    return len(p) >= 2 and set(p) <= set(g)

def acc(traces, lenient=False):
    return sum((lenient_ok(t) if lenient else t["correct"]) for t in traces) / len(traces)

def paired(ref, test, lenient=False):
    """Exact two-sided sign test on problems fixed (wrong -> right) and broke (right -> wrong)."""
    r = {t["id"]: t for t in ref}; s = {t["id"]: t for t in test}
    assert set(r) == set(s), "configurations were not run on the same problems"
    f = lambda t: lenient_ok(t) if lenient else t["correct"]
    fixed = sum((not f(r[i])) and f(s[i]) for i in r); broke = sum(f(r[i]) and (not f(s[i])) for i in r)
    p = 1.0 if fixed + broke == 0 else binomtest(fixed, fixed + broke, 0.5).pvalue
    return fixed, broke, p

bad = 0
def check(label, got, want, tol=0.0015):
    global bad
    ok = abs(got - want) <= tol
    bad += (not ok)
    print(f"  [{'ok' if ok else 'MISMATCH'}] {label}: recomputed {got:.3f} vs saved {want:.3f}")

print("== Main study: accuracy and paired tests (compared with summary_table.csv / paired_tests.csv)")
summ = pd.read_csv(MAIN / "summary_table.csv", index_col=[0, 1]); pt = pd.read_csv(MAIN / "paired_tests.csv")
rows = []
for kind in ("gsm", "hotpot"):
    base_all = load(MAIN / f"traces_baseline_{kind}.jsonl")
    for cfg in ["baseline", "all", "only_evidence", "only_grounding", "only_input", "only_loop", "only_quote"]:
        tr = load(MAIN / f"traces_{cfg}_{kind}.jsonl"); n = len(tr)
        ref = [t for t in base_all if t["id"] in {x["id"] for x in tr}]
        row = dict(dataset=kind, config=cfg, n=n, strict=round(acc(tr), 3), lenient=round(acc(tr, True), 3))
        if cfg != "baseline":
            fx, br, p = paired(ref, tr); row.update(fixed=fx, broke=br, p=round(p, 3))
        rows.append(row)
        check(f"{kind}/{cfg} strict acc", acc(tr), summ.loc[(kind, cfg), "strict_acc"])
        check(f"{kind}/{cfg} lenient acc", acc(tr, True), summ.loc[(kind, cfg), "lenient_acc"])
        if cfg != "baseline":
            w = pt[(pt.metric == "strict") & (pt.kind == kind) & (pt.config == cfg)].iloc[0]
            if pd.isna(w.p_value):      # the notebook leaves p blank when nothing changed (0 fixed, 0 broke)
                check(f"{kind}/{cfg} fixed/broke (p undefined, nothing changed)", float((fx, br) == (0, 0)), 1.0)
            else:
                check(f"{kind}/{cfg} fixed/broke/p", (fx * 1000 + br) / 1000 + p, (w.fixed * 1000 + w.broke) / 1000 + w.p_value)
print(pd.DataFrame(rows).fillna("").to_string(index=False))

print("\n== Replication on 100 new HotpotQA problems (compared with replication_result.csv)")
b, e, et = (load(REP / f"traces_rep_{c}_hotpot.jsonl") for c in ("baseline", "evidence", "evidence_type"))
orig_ids = {t["id"] for t in load(MAIN / "traces_baseline_hotpot.jsonl")}
print(f"  overlap with the original 100 problems: {len({t['id'] for t in b} & orig_ids)} (should be 0)")
bad += len({t['id'] for t in b} & orig_ids) != 0
rep = pd.read_csv(REP / "replication_result.csv"); out = []
for ref_name, ref, tst_name, tst in [("baseline", b, "evidence", e), ("baseline", b, "evidence_type", et), ("evidence", e, "evidence_type", et)]:
    for lenient in (False, True):
        fx, br, p = paired(ref, tst, lenient); sc = "lenient" if lenient else "strict"
        out.append(dict(reference=ref_name, tested=tst_name, scoring=sc, ref_acc=round(acc(ref, lenient), 2), tested_acc=round(acc(tst, lenient), 2), fixed=fx, broke=br, p_value=round(p, 3)))
        w = rep[(rep.reference == ref_name) & (rep.tested == tst_name) & (rep.scoring == sc)].iloc[0]
        check(f"{ref_name}->{tst_name} {sc} fixed/broke/p", (fx * 1000 + br) / 1000 + p, (w.fixed * 1000 + w.broke) / 1000 + w.p_value)
print(pd.DataFrame(out).to_string(index=False))
print("\n== Loop check: runs that hit the 8-step limit")
for cfg in ("baseline", "all"):
    T = load(MAIN / f"traces_{cfg}_hotpot.jsonl"); lim = [t for t in T if t["status"] == "max_steps"]
    rej_runs = sum(any(s.get("verifier") for s in t["steps"]) for t in lim)
    n_steps = sum(len(t["steps"]) for t in lim); n_rej = sum(1 for t in lim for s in t["steps"] if s.get("verifier"))
    share = f"{n_rej / n_steps:.0%}" if n_steps else "n/a"
    print(f"  HotpotQA {cfg}: {len(lim)} run(s) hit the limit; {rej_runs} contain verifier rejections; rejections are {share} of their steps")

LABELS = ROOT / "results" / "to_label_claude_labeled.csv"
if LABELS.exists():
    from sklearn.metrics import cohen_kappa_score
    d = pd.read_csv(LABELS)
    agree = int((d.auto_label == d.claude_label).sum())
    print("\n== Label check (rule-based labels vs an independent LLM labelling; no human labels exist)")
    print(f"  {agree} of {len(d)} agree ({agree / len(d):.0%}); Cohen's kappa = {cohen_kappa_score(d.auto_label, d.claude_label):.2f}")

print("\nALL CHECKS PASSED" if not bad else f"\n{bad} MISMATCH(ES): see above"); sys.exit(1 if bad else 0)
