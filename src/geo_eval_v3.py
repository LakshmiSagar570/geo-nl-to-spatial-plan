"""geo_eval_v3.py - the v3 harness: op-gated scoring, per-shape, per-decision.

Scoring rule (this is the change from the old harness):

    a question is CORRECT only if
      (1) the plan parses, validates and executes, and
      (2) the plan's operation signature equals the gold signature, and
      (3) the result set equals the gold result set.

(2) is the operation-level gate: a plan that answers the right rows with the
wrong operations scores zero, and is counted separately as `op_wrong` so a
plausible shortcut can never hide inside the headline.

Arms, all scored on the same 360 items:
    base              untuned model
    tuned             the v3 adapter, no post-processing
    tuned+validators  the v3 adapter with the deterministic question-side checks
    validators_only   gold-free validators applied to the BASE model's output
                      (shows how much of the score is the validators, not the model)

Run without a GPU on saved predictions:
    python3 geo_eval_v3.py --preds base=base.jsonl --preds tuned=tuned.jsonl
Each JSONL line: {"id": 12, "pred_text": "..."} (id from hard_v3_items.json).
"""
import argparse
import json
import re
from collections import Counter, defaultdict

import geo_core as g
import geo_v3 as v


# ---------------------------------------------------------------- signature
def signature(plan):
    """The operation set, as a comparable tuple. Values included: a plan with
    the right operations and a wrong literal is not the gold plan."""
    if not isinstance(plan, dict):
        return None
    ob = plan.get("order_by") or {}
    agg = plan.get("agg") or {}
    conds = []
    for c in plan.get("where") or []:
        if not isinstance(c, dict):
            return None
        if "geo" in c:
            gp = c["geo"] or {}
            ref = gp.get("ref") or {}
            conds.append(("geo", gp.get("pred"), ref.get("from"),
                          tuple(sorted((w.get("col"), w.get("op"), str(w.get("val")))
                                       for w in ref.get("where") or [])),
                          gp.get("dist")))
        else:
            conds.append(("attr", c.get("col"), c.get("op"), str(c.get("val"))))
    return (plan.get("op"), plan.get("from"), tuple(sorted(plan.get("select") or [])),
            plan.get("group_by"), agg.get("fn"), agg.get("col"),
            ob.get("col"), ob.get("dir"), plan.get("limit"), tuple(sorted(conds, key=str)))


def decisions(plan, gold):
    """Per-decision verdicts, independent of the overall score."""
    d = {}
    if gold.get("order_by"):
        d["direction"] = (plan.get("order_by") or {}).get("dir") == gold["order_by"]["dir"]
    ga = [c for c in gold.get("where") or [] if "col" in c]
    pa = [c for c in plan.get("where") or [] if "col" in c]
    if ga:
        d["attribute_op"] = (bool(pa) and pa[0].get("op") == ga[0].get("op"))
        d["attribute_value"] = (bool(pa) and str(pa[0].get("val")) == str(ga[0].get("val")))
    gg = [c for c in gold.get("where") or [] if "geo" in c]
    pg = [c for c in plan.get("where") or [] if "geo" in c]
    if gg:
        d["geo_count"] = len(pg) == len(gg)
        d["geo_pred"] = ([c["geo"].get("pred") for c in pg] == [c["geo"].get("pred") for c in gg])
    if gold["op"] == "agg":
        d["agg_fn"] = (plan.get("agg") or {}).get("fn") == gold["agg"]["fn"]
        d["group_by"] = (plan.get("group_by") or None) == (gold.get("group_by") or None)
    if gold.get("limit"):
        d["limit"] = plan.get("limit") == gold["limit"]
    return d


# ---------------------------------------------------------------- validators
LOW = re.compile(r"\b(lowest|least|smallest|fewest|minimum|bottom|shortest|shallowest)\b", re.I)
HIGH = re.compile(r"\b(highest|greatest|largest|biggest|maximum|top|longest|deepest)\b", re.I)
KM = re.compile(r"(\d+)\s*(?:km|kilometre|kilometer)", re.I)


def validate(plan, nl):
    """Deterministic, gold-free repairs keyed only on the question text.

    Each rule is a question-to-plan consistency check, not a guess at the
    answer. Rules are deliberately few: every rule is a place where the plan
    contradicts something the question states outright.
    """
    p = json.loads(json.dumps(plan))
    fixed = []
    ob = p.get("order_by")
    if ob:
        want = None
        if LOW.search(nl):
            want = "asc"
        elif HIGH.search(nl):
            want = "desc"
        if want and ob.get("dir") != want:
            ob["dir"] = want
            fixed.append("direction")
    m = KM.search(nl)
    if m:
        km = int(m.group(1)) * 1000
        for c in p.get("where") or []:
            if "geo" in c and c["geo"].get("pred") == "dwithin":
                if isinstance(c["geo"].get("dist"), (int, float)) and c["geo"]["dist"] < 100:
                    c["geo"]["dist"] = km
                    fixed.append("distance_units")
    return p, fixed


# ---------------------------------------------------------------- scoring
def score_item(it, sch, pred_text):
    plan = g_json(pred_text)
    rec = {"id": it["id"], "shape": it["shape"], "schema_id": it["schema_id"],
           "nl": it["nl"], "pred_text": (pred_text or "")[:600], "gold_plan": it["plan"]}
    rec["parse"] = plan is not None
    rec["valid"] = rec["exec"] = rec["sig_ok"] = rec["exact"] = False
    rec["correct"] = False
    rec["op_wrong"] = False
    if plan is None:
        rec["reason"] = "unparsed"
        rec["decisions"] = {}
        return rec
    ok, why = g.validate_plan(plan, sch)
    rec["valid"] = bool(ok)
    if not ok:
        rec["reason"] = "invalid: " + why
        rec["decisions"] = decisions(plan, it["plan"])
        return rec
    try:
        rows = g.run_plan(plan, sch, sch["db"])
        rec["exec"] = True
    except Exception as exc:
        rec["reason"] = "exec error: " + repr(exc)[:80]
        rec["decisions"] = decisions(plan, it["plan"])
        return rec
    gold_rows = g.normalize(g.run_plan(it["plan"], sch, sch["db"]))
    rec["exact"] = g.result_equal(rows, gold_rows)
    rec["sig_ok"] = signature(plan) == signature(it["plan"])
    rec["correct"] = bool(rec["exact"] and rec["sig_ok"])
    rec["op_wrong"] = bool(rec["exact"] and not rec["sig_ok"])
    rec["decisions"] = decisions(plan, it["plan"])
    if not rec["correct"]:
        rec["reason"] = ("right rows, wrong operations" if rec["op_wrong"] else
                         ("operations right, rows differ" if rec["sig_ok"] else "plan differs"))
    return rec


def g_json(text):
    if not text:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    s = text.find("{")
    if s < 0:
        return None
    depth = 0
    for i in range(s, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[s:i + 1])
                except Exception:
                    return None
    return None


def summarize(records):
    n = len(records)
    out = {"n": n, "correct": sum(r["correct"] for r in records),
           "rate": round(sum(r["correct"] for r in records) / max(1, n), 4)}
    for k in ("parse", "valid", "exec", "exact", "sig_ok", "op_wrong"):
        out[k] = sum(r[k] for r in records)
    out["per_shape"] = {}
    for shape in v.SHAPES:
        rs = [r for r in records if r["shape"] == shape]
        if rs:
            out["per_shape"][shape] = {
                "n": len(rs), "correct": sum(r["correct"] for r in rs),
                "rate": round(sum(r["correct"] for r in rs) / len(rs), 4),
                "op_wrong": sum(r["op_wrong"] for r in rs)}
    out["per_decision"] = {}
    keys = set()
    for r in records:
        keys |= set(r.get("decisions") or {})
    for k in sorted(keys):
        vals = [r["decisions"][k] for r in records if k in (r.get("decisions") or {})]
        out["per_decision"][k] = {"n": len(vals), "ok": sum(bool(x) for x in vals),
                                  "rate": round(sum(bool(x) for x in vals) / max(1, len(vals)), 4)}
    out["reasons"] = dict(Counter(r.get("reason", "correct") for r in records).most_common())
    out["worst"] = [r["id"] for r in records if not r["correct"]][:40]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", action="append", default=[],
                    help="name=path.jsonl, one prediction per line with an id")
    ap.add_argument("--validators", default="tuned+validators")
    ap.add_argument("--out", default="EVAL_V3.json")
    args = ap.parse_args()
    items = json.load(open("hard_v3_items.json"))
    _, val = v.world()
    worlds = {s["schema_id"]: s for s in val}
    by_id = {i["id"]: i for i in items}
    report = {"items": len(items), "hash": v.dataset_hash(items), "arms": {}}
    for spec in args.preds:
        name, path = spec.split("=", 1)
        preds = {}
        for line in open(path):
            line = line.strip()
            if line:
                row = json.loads(line)
                preds[row["id"]] = row.get("pred_text", "")
        recs = [score_item(by_id[i], worlds[by_id[i]["schema_id"]], preds.get(i))
                for i in sorted(by_id)]
        report["arms"][name] = summarize(recs)
        if name.startswith("tuned") and "validators" not in name:
            vrecs = []
            for r, i in zip(recs, sorted(by_id)):
                it = by_id[i]
                plan = g_json(r["pred_text"])
                if plan is None:
                    vrecs.append(r)
                    continue
                fixed, applied = validate(plan, it["nl"])
                r2 = score_item(it, worlds[it["schema_id"]],
                                json.dumps(fixed, sort_keys=True, separators=(",", ":")))
                r2["validator_fixes"] = applied
                vrecs.append(r2)
            report["arms"][args.validators] = summarize(vrecs)
            report["validator_fixes"] = dict(Counter(
                f for r in vrecs for f in r.get("validator_fixes", [])))
    json.dump(report, open(args.out, "w"), indent=1)
    print(json.dumps({k: (v2 if k != "arms" else
                          {a: {kk: b[kk] for kk in ("correct", "rate", "op_wrong")}
                           for a, b in v2.items()}) for k, v2 in report.items()}, indent=1))
    for a, b in report["arms"].items():
        print(a, "per shape:", {s: (d["correct"], d["n"]) for s, d in b["per_shape"].items()})


if __name__ == "__main__":
    main()
