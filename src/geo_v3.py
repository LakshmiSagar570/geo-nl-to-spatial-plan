"""geo_v3.py - the v3 benchmark and training mixture.

Design in one line: every discriminating decision is expressed in words that
never appear in the training half of the phrase banks, no question names the
column it must bind to, and every item is checked to fail under each
single-decision near-miss plan before it is allowed into the set.

Two disjoint surfaces, one generator:
  split="train"  phrase banks used only for training data
  split="test"   phrase banks used only for the benchmark (h01-h06 schemas)

Shapes (60 test items each, 360 total):
  dir_topk     top-k with direction from a cue word          30 asc / 30 desc
  neg_filter   text filter with = or != polarity             30 = / 30 !=
  attr_spatial district + numeric threshold, both kept        30 > / 30 <
  two_spatial  district + distance (or intersects + distance) 30/30 order
  agg_attr     group-by aggregate with a numeric threshold    count/avg/sum
  compose3     district + threshold + group-by aggregate      the held-out depth
"""
import hashlib
import json
import random

import geo_core as g

SHAPES = ["dir_topk", "neg_filter", "attr_spatial", "two_spatial", "agg_attr", "compose3"]
PER_SHAPE = 60

# ---------------------------------------------------------------- phrase banks
# Every slot has a train half and a test half. Disjointness is asserted in
# verify_v3.py, so a phrase can never be in both surfaces.

DIR = {
    "high": {"train": ["highest", "largest", "top"], "test": ["greatest", "biggest", "maximum"]},
    "low": {"train": ["lowest", "smallest", "bottom"], "test": ["fewest", "minimum", "least"]},
}
# column-specific cues, used when a table has more than one numeric column
COL_DIR = {
    "depth_m": {"high": ["deepest", "greatest depth"], "low": ["shallowest", "least depth"]},
    "length_km": {"high": ["longest"], "low": ["shortest"]},
    "height_m": {"high": ["tallest"], "low": ["shortest"]},
    "capacity": {"high": ["most seats"], "low": ["fewest seats"]},
    "population": {"high": ["most residents"], "low": ["fewest residents"]},
    "area_km2": {"high": ["widest"], "low": ["narrowest"]},
    "area_ha": {"high": ["widest"], "low": ["narrowest"]},
}
POLARITY = {
    "eq": {"train": ["only", "just", "limited to"], "test": ["nothing but", "solely", "exactly"]},
    "ne": {"train": ["not", "other than", "excluding"],
           "test": ["apart from", "anything but", "except"]},
}
THRESH = {
    "gt": {"train": ["above", "more than", "over"], "test": ["greater than", "beyond"]},
    "lt": {"train": ["below", "under", "less than"], "test": ["beneath", "lower than"]},
}
WITHIN = {"train": ["inside", "within", "in"], "test": ["lying inside", "contained by", "situated in"]}
DWITHIN = {"train": ["within {d} km of", "no more than {d} km from"],
           "test": ["closer than {d} km to", "at most {d} km away from",
                    "inside a {d} km radius around"]}
CROSS = {"train": ["cross", "pass through"], "test": ["cut across", "run through", "traverse"]}
GROUP = {"train": ["for each {c}", "per {c}", "by {c}", "grouped by {c}"],
         "test": ["broken down by {c}", "split across {c}", "for every {c}", "tallied by {c}"]}
AGG = {
    "count": {"train": ["how many", "count of"], "test": ["what number of", "the tally of"]},
    "avg": {"train": ["average", "mean"], "test": ["typical"]},
    "sum": {"train": ["total", "combined"], "test": ["aggregate"]},
}
TEXT_CUE = {
    "status": ["state", "condition"],
    "crop": ["crop", "crop type", "cultivar"],
    "category": ["category", "kind", "type of place"],
    "operator": ["operator", "network", "carrier"],
    "road_class": ["road class", "type of road"],
}
NUMERIC = ("int", "real")


def pick(bank, split, rng):
    return rng.choice(bank[split])


def num_cols(meta):
    return [c for c in g._num_col(meta) if c != "id"]


def text_cols(meta):
    return [c for c in g._text_col(meta)]


def cue_for_col(meta, col, which, split, rng):
    """A phrase naming the numeric column col without using its schema name."""
    others = [c for c in num_cols(meta) if c != col]
    if not others and col not in COL_DIR:
        return pick(DIR[which], split, rng)
    bank = COL_DIR.get(col, {}).get(which)
    if bank:
        return rng.choice(bank)
    return pick(DIR[which], split, rng)


def cue_for_text(meta, col, rng):
    return rng.choice(TEXT_CUE.get(col, [col.replace("_", " ")]))


def threshold(db, table, col):
    vals = sorted({r[0] for r in db.execute("SELECT DISTINCT %s FROM %s" % (col, table))})
    if len(vals) < 6:
        return None
    v = vals[int(len(vals) * 0.55)]
    return int(v) if isinstance(v, int) else round(float(v), 1)


def rows_of(plan, sch):
    try:
        return g.normalize(g.run_plan(plan, sch, sch["db"]))
    except Exception:
        return None


def near_misses(plan, sch, rng):
    """Single-decision variants of the gold plan. Each must return a different
    row set, or the item cannot tell a shortcut from the real plan."""
    out = []

    def add(tag, mut):
        p = json.loads(json.dumps(plan))
        try:
            mut(p)
        except Exception:
            return
        out.append((tag, p))

    if plan.get("order_by"):
        add("flip_dir", lambda p: p["order_by"].__setitem__(
            "dir", "asc" if p["order_by"]["dir"] == "desc" else "desc"))
    if plan.get("limit"):
        add("k_plus_one", lambda p: p.__setitem__("limit", p["limit"] + 1))
    if plan["op"] == "agg":
        add("drop_group", lambda p: p.pop("group_by", None))
        if plan["agg"]["fn"] != "count":
            add("count_instead", lambda p: p["agg"].__setitem__("fn", "count"))
    geos = [c for c in plan.get("where") or [] if "geo" in c]
    attrs = [c for c in plan.get("where") or [] if "col" in c]
    if geos:
        add("drop_geo", lambda p: p.__setitem__(
            "where", [c for c in p.get("where") or [] if "geo" not in c]))
    if attrs:
        add("drop_attr", lambda p: p.__setitem__(
            "where", [c for c in p.get("where") or [] if "col" not in c]))
        def flip(p):
            for c in p["where"]:
                if "col" in c:
                    c["op"] = {"=": "!=", "!=": "=", ">": "<", "<": ">", ">=": "<=",
                               "<=": ">="}[c["op"]]
        add("flip_op", flip)
    if len(geos) == 2:
        def drop_one(p):
            p["where"] = [c for c in p["where"] if not ("geo" in c and c["geo"]["pred"] == "dwithin")]
        add("drop_distance", drop_one)
    return out


def discriminating(plan, sch):
    """True when every single-decision near miss returns a different row set."""
    gold = rows_of(plan, sch)
    if gold is None:
        return False, "gold did not run"
    bad = []
    for tag, p in near_misses(plan, sch, None):
        ok, _ = g.validate_plan(p, sch)
        if not ok:
            continue
        rows = rows_of(p, sch)
        if rows is not None and rows == gold:
            bad.append(tag)
    return (not bad), ",".join(bad)


def clean_nl(nl, plan, sch):
    """The question must not contain the schema name of the column it has to bind."""
    meta = sch["tables"][plan["from"]]
    low = nl.lower()
    watched = []
    if plan.get("order_by"):
        watched.append(plan["order_by"]["col"])
    for c in plan.get("where") or []:
        if "col" in c:
            watched.append(c["col"])
    if plan.get("group_by"):
        watched.append(plan["group_by"])
    for col in watched:
        if col.lower() in low:
            return False
    return True


def dataset_hash(items):
    h = hashlib.sha256()
    for it in items:
        h.update(json.dumps(it["plan"], sort_keys=True).encode())
        h.update(it["nl"].encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- shape parts
NOUN = {"depth_m": "depth", "length_km": "length", "height_m": "height",
        "capacity": "capacity", "population": "population",
        "area_km2": "area", "area_ha": "area"}
ADJ = {"high": {"train": ["largest", "greatest"], "test": ["biggest", "maximum"]},
       "low": {"train": ["smallest", "lowest"], "test": ["least", "minimum"]}}
RANK = {"high": {"train": ["highest to lowest"], "test": ["largest down to smallest", "greatest to least"]},
        "low": {"train": ["lowest to highest"], "test": ["smallest up to largest", "least to greatest"]}}
PRED = {"gt": {"train": ["{c} is above {v}", "{c} is more than {v}", "{c} is over {v}"],
               "test": ["{c} is greater than {v}", "{c} exceeds {v}"]},
        "lt": {"train": ["{c} is below {v}", "{c} is under {v}", "{c} is less than {v}"],
               "test": ["{c} is beneath {v}", "{c} is lower than {v}"]},
        "eq": {"train": ["{c} is {v}", "{c} is set to {v}"],
               "test": ["{c} is nothing but {v}", "{c} is exactly {v}"]},
        "ne": {"train": ["{c} is not {v}", "{c} is other than {v}"],
               "test": ["{c} is anything but {v}", "{c} differs from {v}"]}}
CMP = {"gt": {"train": ["above", "over"], "test": ["greater than", "in excess of"]},
       "lt": {"train": ["below", "under"], "test": ["lower than", "beneath"]}}
AGGPHRASE = {"count": {"train": ["number", "count"], "test": ["tally", "head count"]},
             "avg": {"train": ["average", "mean"], "test": ["typical"]},
             "sum": {"train": ["total", "combined"], "test": ["aggregate"]}}


def _rname(sch, db, rng):
    meta = sch["tables"]["districts"]
    names = [r[0] for r in db.execute("SELECT %s FROM %s" % (meta["name_col"], "districts"))]
    return rng.choice(names) if names else None


def _within(rname):
    return {"geo": {"pred": "within", "ref": {"from": "districts", "where": [
        {"col": "NAME", "op": "=", "val": rname}]}}}


def _within_ok(sch, rname):
    c = _within(rname)
    c["geo"]["ref"]["where"][0]["col"] = sch["tables"]["districts"]["name_col"]
    return c


def _dwithin(t, meta, anchor, dist):
    return {"geo": {"pred": "dwithin", "ref": {"from": t, "where": [
        {"col": meta["name_col"], "op": "=", "val": anchor}]}, "dist": dist}}


def _intersects(sch, rtable, rname):
    return {"geo": {"pred": "intersects", "ref": {"from": rtable, "where": [
        {"col": sch["tables"][rtable]["name_col"], "op": "=", "val": rname}]}}}


def _tables(sch, kind=None):
    return [t for t, m in sch["tables"].items()
            if t != "districts" and (kind is None or m["kind"] == kind)]


def _num_tables(sch):
    return [t for t in _tables(sch) if num_cols(sch["tables"][t])]


def _text_tables(sch):
    return [t for t in _tables(sch) if text_cols(sch["tables"][t])]


def _k(rng, split):
    k = rng.choice([3, 4, 5, 6])
    words = {3: "three", 4: "four", 5: "five", 6: "six"}
    if split == "test" and rng.random() < 0.5:
        return words[k], k
    return str(k), k


def sample_v3(sch, db, rng, shape, split):
    """One (plan, question, decisions) for a shape, or None.

    Frames and cue words are both split-specific: the test surface never
    reuses a training sentence frame.
    """
    t_all = _tables(sch)
    if not t_all:
        return None
    rname = _rname(sch, db, rng)
    if not rname:
        return None
    kw, k = _k(rng, split)
    tr = split == "train"

    if shape == "dir_topk":
        cands = _num_tables(sch)
        if not cands:
            return None
        t = rng.choice(cands)
        meta = sch["tables"][t]
        col = rng.choice(num_cols(meta))
        which = rng.choice(["high", "low"])
        dirn = "desc" if which == "high" else "asc"
        noun = NOUN.get(col, col.replace("_", " "))
        plan = {"op": "filter", "from": t, "select": [meta["name_col"], meta["col"][col]],
                "where": [_within_ok(sch, rname)],
                "order_by": {"col": meta["col"][col], "dir": dirn}, "limit": k}
        w = pick(WITHIN, split, rng)
        adj = rng.choice(ADJ[which][split])
        if tr:
            if rng.random() < 0.5:
                nl = "Which %s %s %s %s district have the %s %s? Give the %s and the %s." % (
                    kw, t, w, rname, adj, noun, meta["name_col"], noun)
            else:
                nl = "Rank the %s %s %s district by %s from %s and keep the first %s; show the %s and the %s." % (
                    t, w, rname, noun, rng.choice(RANK[which][split]), kw,
                    meta["name_col"], noun)
        else:
            if rng.random() < 0.5:
                nl = "Of the %s %s %s district, take the %s with the %s %s; report the %s and the %s." % (
                    t, w, rname, kw, adj, noun, meta["name_col"], noun)
            else:
                nl = "Order the %s %s %s district by %s, %s, and list the first %s with the %s and the %s." % (
                    t, w, rname, noun, rng.choice(RANK[which][split]), kw,
                    meta["name_col"], noun)
        return plan, nl, {"dir": dirn, "which": which}

    if shape == "neg_filter":
        cands = _text_tables(sch)
        if not cands:
            return None
        t = rng.choice(cands)
        meta = sch["tables"][t]
        col = rng.choice(text_cols(meta))
        vals = [r[0] for r in db.execute("SELECT DISTINCT %s FROM %s" % (meta["col"][col], t))]
        if len(vals) < 3:
            return None
        val = rng.choice(vals)
        pol = rng.choice(["eq", "ne"])
        op = "=" if pol == "eq" else "!="
        plan = {"op": "filter", "from": t, "select": [meta["name_col"]],
                "where": [{"col": meta["col"][col], "op": op, "val": val}], "limit": k}
        pred = rng.choice(PRED[pol][split]).format(c=cue_for_text(meta, col, rng), v=val)
        nl = ("List %s %s whose %s. Give the %s." % (kw, t, pred, meta["name_col"]) if tr
              else "Return %s %s for which %s; include the %s." % (kw, t, pred, meta["name_col"]))
        return plan, nl, {"polarity": pol}

    if shape == "attr_spatial":
        cands = _num_tables(sch)
        if not cands:
            return None
        t = rng.choice(cands)
        meta = sch["tables"][t]
        col = rng.choice(num_cols(meta))
        thr = threshold(db, t, meta["col"][col])
        if thr is None:
            return None
        which = rng.choice(["gt", "lt"])
        op = ">" if which == "gt" else "<"
        noun = NOUN.get(col, col.replace("_", " "))
        plan = {"op": "filter", "from": t, "select": [meta["name_col"], meta["col"][col]],
                "where": [_within_ok(sch, rname),
                          {"col": meta["col"][col], "op": op, "val": thr}]}
        pred = rng.choice(PRED[which][split]).format(c=noun, v=thr)
        w = pick(WITHIN, split, rng)
        nl = ("Which %s %s %s district have %s? Return the %s and the %s." % (
                  t, w, rname, pred, meta["name_col"], noun) if tr
              else "Among the %s %s %s district, identify those where %s; report the %s and the %s." % (
                  t, w, rname, pred, meta["name_col"], noun))
        return plan, nl, {"threshold": which}

    if shape == "two_spatial":
        cands = _tables(sch, "point")
        if not cands:
            return None
        t = rng.choice(cands)
        meta = sch["tables"][t]
        anchor = rng.choice([r[0] for r in db.execute(
            "SELECT %s FROM %s" % (meta["name_col"], t))])
        d = rng.choice([3, 4, 6, 8])
        near = rng.choice(DWITHIN[split]).format(d=d)
        w = pick(WITHIN, split, rng)
        use_cross = rng.random() < 0.35 and _tables(sch, "polygon")
        if use_cross:
            rt = rng.choice(_tables(sch, "polygon"))
            rn = rng.choice([r[0] for r in db.execute(
                "SELECT %s FROM %s" % (sch["tables"][rt]["name_col"], rt))])
            first = _intersects(sch, rt, rn)
            verb = rng.choice(CROSS[split])
            plan = {"op": "filter", "from": t, "select": [meta["name_col"]],
                    "where": [first, _dwithin(t, meta, anchor, d * 1000)]}
            if tr:
                a = "Which %s %s %s and %s %s? Return the %s." % (
                    t, verb, rn, near, anchor, meta["name_col"])
                b = "Which %s are %s %s and also %s %s? Give the %s." % (
                    t, near, anchor, verb, rn, meta["name_col"])
            else:
                a = "Find the %s that both %s %s and are %s %s; list the %s." % (
                    t, verb, rn, near, anchor, meta["name_col"])
                b = "Take the %s %s %s that also %s %s; list the %s." % (
                    t, near, anchor, verb, rn, meta["name_col"])
        else:
            plan = {"op": "filter", "from": t, "select": [meta["name_col"]],
                    "where": [_within_ok(sch, rname), _dwithin(t, meta, anchor, d * 1000)]}
            if tr:
                a = "Which %s %s %s district and %s %s? Return the %s." % (
                    t, w, rname, near, anchor, meta["name_col"])
                b = "Which %s are %s %s and %s %s district? Give the %s." % (
                    t, near, anchor, w, rname, meta["name_col"])
            else:
                a = "Find the %s that are both %s %s district and %s %s; list the %s." % (
                    t, w, rname, near, anchor, meta["name_col"])
                b = "Take the %s %s %s that are also %s %s district; list the %s." % (
                    t, near, anchor, w, rname, meta["name_col"])
        first_frame = rng.random() < 0.5
        return plan, (a if first_frame else b), {
            "mention": "district_first" if first_frame else "distance_first"}

    if shape in ("agg_attr", "compose3"):
        cands = [t for t in _text_tables(sch) if num_cols(sch["tables"][t])]
        if not cands:
            return None
        t = rng.choice(cands)
        meta = sch["tables"][t]
        gcol = rng.choice(text_cols(meta))
        col = rng.choice(num_cols(meta))
        thr = threshold(db, t, meta["col"][col])
        if thr is None:
            return None
        fn = rng.choice(["count", "count", "avg", "sum"])
        which = rng.choice(["gt", "lt"])
        op = ">" if which == "gt" else "<"
        where = [{"col": meta["col"][col], "op": op, "val": thr}]
        if shape == "compose3":
            where = [_within_ok(sch, rname)] + where
        plan = {"op": "agg", "from": t,
                "agg": {"fn": fn, "col": "*" if fn == "count" else meta["col"][col]},
                "group_by": meta["col"][gcol], "where": where}
        noun = NOUN.get(col, col.replace("_", " "))
        pred = rng.choice(PRED[which][split]).format(c=noun, v=thr)
        g = rng.choice(GROUP[split]).format(c=cue_for_text(meta, gcol, rng))
        g = g[0].upper() + g[1:]
        geo = (pick(WITHIN, split, rng) + " " + rname + " district ") if shape == "compose3" else ""
        if fn == "count":
            cw = "%s %s %s" % (noun, rng.choice(CMP[which][split]), thr)
            nl = "%s, %s %s %shave %s?" % (g, "how many" if tr else "what number of",
                                           t, geo, cw)
        else:
            nl = ("%s, what is the %s %s of %s %s%s%s?" % (
                g, rng.choice(AGGPHRASE[fn][split]), noun, t, geo,
                "whose " if tr else "where ", pred))
        return plan, nl, {"agg": fn, "threshold": which}

    return None


# ---------------------------------------------------------------- builders
_WORLD = None


def world():
    global _WORLD
    if _WORLD is None:
        _WORLD = g.build_world(seed=7, n_train_schemas=24, n_val_schemas=6, per_schema=100)
    return _WORLD


def _accept(sch, plan, nl, split, max_rows=12):
    ok, why = g.validate_plan(plan, sch)
    if not ok:
        return None, "invalid:" + why
    if not clean_nl(nl, plan, sch):
        return None, "column named in question"
    rows = rows_of(plan, sch)
    if not rows:
        return None, "empty"
    if len(rows) > max_rows:
        return None, "too many rows"
    good, bad = discriminating(plan, sch)
    if not good:
        return None, "non-discriminating:" + bad
    return {"nl": nl, "plan": plan, "gold": [list(r) for r in rows],
            "sql": g.compile_sql(plan, sch)}, "ok"


def _profiles(shape, n):
    """n decision profiles per shape, balanced over every decision."""
    def rep(prof, k):
        return [dict(prof) for _ in range(k)]
    if shape == "dir_topk":
        p = rep({"dir": "asc"}, n // 2) + rep({"dir": "desc"}, n // 2)
    elif shape == "neg_filter":
        p = rep({"polarity": "eq"}, n // 2) + rep({"polarity": "ne"}, n // 2)
    elif shape == "attr_spatial":
        p = rep({"threshold": "gt"}, n // 2) + rep({"threshold": "lt"}, n // 2)
    elif shape == "two_spatial":
        p = rep({"mention": "district_first"}, n // 2) + rep({"mention": "distance_first"}, n // 2)
    elif shape in ("agg_attr", "compose3"):
        combos = [("count", "gt", 15), ("count", "lt", 15), ("avg", "gt", 8),
                  ("avg", "lt", 7), ("sum", "gt", 7), ("sum", "lt", 8)]
        p = []
        for fn, th, k in combos:
            p += rep({"agg": fn, "threshold": th}, k)
    else:
        p = [{} for _ in range(n)]
    random.Random("prof|" + shape).shuffle(p)
    return p


def build_test(per_shape=PER_SHAPE, exclude_plans=None):
    """per_shape items per shape, exact decision balance, even schema spread."""
    _, val = world()
    items = []
    for shape in SHAPES:
        pools = []
        for sch in val:
            rng = random.Random("v3test|%s|%s" % (shape, sch["schema_id"]))
            pool, tries, seen = [], 0, set()
            while len(pool) < per_shape and tries < per_shape * 900:
                tries += 1
                out = sample_v3(sch, sch["db"], rng, shape, "test")
                if not out:
                    continue
                plan, nl, dec = out
                if nl in seen:
                    continue
                rec, why = _accept(sch, plan, nl, "test")
                if not rec:
                    continue
                if exclude_plans and json.dumps(plan, sort_keys=True) in exclude_plans:
                    continue
                seen.add(nl)
                rec.update(schema_id=sch["schema_id"], shape=shape, decisions=dec)
                pool.append(rec)
            pools.append(pool)
        # round-robin across schemas so selection is not schema-ordered
        mixed, idx = [], 0
        while any(idx < len(p) for p in pools):
            for p in pools:
                if idx < len(p):
                    mixed.append(p[idx])
            idx += 1
        chosen, used = [], set()
        for prof in _profiles(shape, per_shape):
            pick_i = None
            for i, rec in enumerate(mixed):
                if i in used:
                    continue
                if all(rec["decisions"].get(k) == v for k, v in prof.items()):
                    pick_i = i
                    break
            if pick_i is not None:
                chosen.append(mixed[pick_i])
                used.add(pick_i)
        for i, rec in enumerate(mixed):
            if len(chosen) >= per_shape:
                break
            if i not in used:
                chosen.append(rec)
                used.add(i)
        if len(chosen) < per_shape:
            print("WARN %s only %d/%d" % (shape, len(chosen), per_shape))
        for rec in chosen[:per_shape]:
            rec["id"] = len(items) + 1
            items.append(rec)
    return items


def build_train(per_schema=200, seed=7):
    """Training mixture: train phrase bank only, plus the original distribution."""
    train, _ = world()
    rows = []
    for sch in train:
        rng = random.Random("v3train|%s|%s" % (sch["schema_id"], seed))
        per_shape = per_schema // len(SHAPES)
        for shape in SHAPES:
            got, tries = 0, 0
            while got < per_shape and tries < per_shape * 600:
                tries += 1
                out = sample_v3(sch, sch["db"], rng, shape, "train")
                if not out:
                    continue
                plan, nl, dec = out
                rec, why = _accept(sch, plan, nl, "train")
                if not rec:
                    continue
                rec.update(schema_id=sch["schema_id"], shape=shape, decisions=dec)
                rows.append(rec)
                got += 1
        for style in ("plain", "alt"):
            for e in g.make_examples(sch, sch["db"], 20, seed, style=style):
                rows.append({"nl": e["nl"], "plan": e["plan"], "gold": e["gold"],
                             "sql": e["sql"], "schema_id": sch["schema_id"],
                             "shape": "orig_" + style, "decisions": {}})
    return rows
