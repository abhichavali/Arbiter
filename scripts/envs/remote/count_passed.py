"""Count of DISTINCT passed skills toward the ten (boss rulings): eval_v2-era ledgers (not pilot/retrain), minus
round2/count_rules.json exclusions, each group counted once. Prints the integer."""
import glob, json, sys
S = sys.argv[1] if len(sys.argv) > 1 else "/workspace/runs/envs/skills"  # usage: count_passed.py [skills_root]
rules = json.load(open(f"{S}/round2/count_rules.json"))
p = set()
for f in glob.glob(f"{S}/*/ledger.jsonl"):
    if "/pilot/" in f or "/retrain/" in f:
        continue
    for l in open(f):
        if l.strip():
            r = json.loads(l)
            if r.get("outcome") in ("passed", "robust"):
                p.add(r["skill"])
p -= set(rules["exclude"])
n = len(p)
for g in rules["groups"]:
    k = len(p & set(g))
    if k > 1:
        n -= k - 1
print(n)
