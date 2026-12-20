"""geo_core.py

Geospatial natural-language -> plan-DSL system.

  * a small set of table archetypes, from which schemas are generated
  * deterministic synthetic data per schema (same seed -> identical bytes)
  * a short JSON plan DSL, compiled to SQL with PostGIS-style spatial functions
  * a runner (sqlite3 + shapely UDFs) that executes the SQL and returns rows
  * result-set-equivalence scoring against the gold plan's result
  * NL question templates, so training data is generated, not hand-written

Everything here is pure stdlib + shapely (no torch), so it runs anywhere.
"""

import hashlib
import json
import math
import random
import sqlite3

import shapely
from shapely import wkb as shp_wkb
from shapely.geometry import LineString, Point, Polygon, box

# --------------------------------------------------------------------------
# 1. archetypes
# --------------------------------------------------------------------------

# name -> (numeric/text columns, geometry kind)
ARCH = {
    "poi": ({"category": "text", "population": "int"}, "point"),
    "stations": ({"capacity": "int"}, "point"),
    "towers": ({"operator": "text", "height_m": "real"}, "point"),
    "wells": ({"depth_m": "real", "status": "text"}, "point"),
    "districts": ({"area_km2": "real"}, "polygon"),
    "lakes": ({"area_km2": "real"}, "polygon"),
    "plots": ({"crop": "text", "area_ha": "real"}, "polygon"),
    "roads": ({"road_class": "text", "length_km": "real"}, "line"),
}

SYNONYMS = {
    "id": ["id", "gid", "fid"],
    "name": ["name", "label", "title"],
    "geom": ["geom", "shape", "wkb_geometry"],
    "category": ["category", "cat", "kind"],
    "population": ["population", "pop", "residents"],
    "capacity": ["capacity", "cap", "seats"],
    "operator": ["operator", "carrier", "network"],
    "height_m": ["height_m", "height", "tower_h"],
    "depth_m": ["depth_m", "depth", "well_depth"],
    "status": ["status", "state", "condition"],
    "area_km2": ["area_km2", "area_sqkm", "area"],
    "crop": ["crop", "crop_type", "cultivar"],
    "area_ha": ["area_ha", "hectares", "area_hectare"],
    "road_class": ["road_class", "class", "road_type"],
    "length_km": ["length_km", "len_km", "length"],
}

VOCAB = {
    "category": ["school", "clinic", "market", "temple", "bank", "fuel", "hospital", "park"],
    "operator": ["Airtel", "Jio", "Vi", "BSNL"],
    "status": ["active", "inactive", "under_repair"],
    "crop": ["rice", "cotton", "groundnut", "millet", "sugarcane"],
    "road_class": ["NH", "SH", "MDR", "village"],
}

DISTRICT_NAMES = ["Nellore", "Kurnool", "Guntur", "Chittoor", "Kadapa", "Ongole",
                  "Anantapur", "Eluru", "Machilipatnam", "Rajahmundry"]
POINT_NOUN = {"poi": "points of interest", "stations": "stations", "towers": "towers",
              "wells": "wells", "lakes": "lakes", "plots": "plots", "roads": "roads",
              "districts": "districts"}
ROW_COUNT = {"poi": 70, "stations": 12, "towers": 18, "wells": 26,
             "districts": 4, "lakes": 6, "plots": 30, "roads": 16}

# geometry storage: WKB blobs in sqlite, PostGIS names for the spatial functions
SPATIAL_FUNCS = ("ST_Within", "ST_Intersects", "ST_Contains", "ST_DWithin", "ST_Distance", "ST_Area")


def _load(b):
    return shp_wkb.loads(bytes(b))


def _register(db):
    def within(a, b):
        return int(_load(a).within(_load(b)))

    def intersects(a, b):
        return int(_load(a).intersects(_load(b)))

    def contains(a, b):
        return int(_load(a).contains(_load(b)))

    def dwithin(a, b, d):
        return int(_load(a).distance(_load(b)) <= float(d))

    def distance(a, b):
        return float(_load(a).distance(_load(b)))

    def area(a):
        return float(_load(a).area)

    db.create_function("ST_Within", 2, within, deterministic=True)
    db.create_function("ST_Intersects", 2, intersects, deterministic=True)
    db.create_function("ST_Contains", 2, contains, deterministic=True)
    db.create_function("ST_DWithin", 3, dwithin, deterministic=True)
    db.create_function("ST_Distance", 2, distance, deterministic=True)
    db.create_function("ST_Area", 1, area, deterministic=True)


# --------------------------------------------------------------------------
# 2. schemas
# --------------------------------------------------------------------------

def make_schema(schema_id, seed):
    """One schema: a districts table plus two tables drawn from the pool."""
    rng = random.Random(f"schema|{schema_id}|{seed}")
    points = [k for k in ARCH if ARCH[k][1] == "point"]
    others = [k for k in ARCH if k != "districts" and k not in points]
    chosen = ["districts", rng.choice(points), rng.choice(others)]
    tables = {}
    for t in chosen:
        cols, gkind = ARCH[t]
        cols = dict(cols)
        syn = {}
        for canonical in ["id", "name", "geom"] + list(cols):
            options = SYNONYMS[canonical]
            syn[canonical] = rng.choice(options) if rng.random() < 0.75 else options[0]
        # keep the three names distinct inside a table
        used = set()
        for k in list(syn):
            base = syn[k]
            cand = base
            n = 2
            while cand in used:
                cand = "%s_%d" % (base, n)
                n += 1
            syn[k] = cand
            used.add(cand)
        columns = [[syn["id"], "int"], [syn["name"], "text"]]
        for c, ty in cols.items():
            columns.append([syn[c], ty])
        columns.append([syn["geom"], "geometry"])
        tables[t] = {
            "kind": gkind,
            "geom_col": syn["geom"],
            "id_col": syn["id"],
            "name_col": syn["name"],
            "columns": columns,
            "col": syn,          # canonical -> schema column name
            "types": dict(list(cols.items()) + [("id", "int"), ("name", "text")]),
        }
    return {"schema_id": schema_id, "tables": tables}


def schema_card(sch):
    lines = []
    for t, meta in sch["tables"].items():
        lines.append("%s(%s)" % (t, ", ".join("%s %s" % (c, ty) for c, ty in meta["columns"])))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 3. data
# --------------------------------------------------------------------------

def _ring(cx, cy, r, rng):
    pts = []
    k = 6
    for i in range(k):
        a = 2 * math.pi * i / k
        rr = r * (0.75 + 0.5 * rng.random())
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return Polygon(pts).buffer(0)


def make_data(sch, seed):
    """Deterministic rows per table: list of dicts with a 'geom' WKB blob."""
    sid = sch["schema_id"]
    out = {}
    for t, meta in sch["tables"].items():
        rng = random.Random("data|%s|%s|%s" % (sid, t, seed))
        n = ROW_COUNT[t]
        rows = []
        if meta["kind"] == "polygon" and t == "districts":
            # 2x2 tiling of a 60 km box with jittered corners
            names = DISTRICT_NAMES[:]
            rng.shuffle(names)
            quads = [(0, 0), (30000, 0), (0, 30000), (30000, 30000)]
            for i, (qx, qy) in enumerate(quads):
                poly = _ring(qx + 15000, qy + 15000, 17000, rng)
                rows.append({"name": names[i], "area_km2": round(poly.area / 1e6, 2), "geom": poly})
        elif meta["kind"] == "polygon":
            for i in range(n):
                cx, cy = rng.uniform(0, 60000), rng.uniform(0, 60000)
                poly = _ring(cx, cy, rng.uniform(500, 3000), rng)
                rows.append({"name": "%s-%02d" % (t[:3].upper(), i + 1),
                             "geom": poly})
        elif meta["kind"] == "line":
            for i in range(n):
                x, y = rng.uniform(0, 60000), rng.uniform(0, 60000)
                pts = [(x, y)]
                for _ in range(3):
                    x += rng.uniform(-12000, 12000)
                    y += rng.uniform(-12000, 12000)
                    pts.append((x, y))
                rows.append({"name": "%s-%02d" % (t[:3].upper(), i + 1), "geom": LineString(pts)})
        else:
            for i in range(n):
                rows.append({"name": "%s-%02d" % (t[:3].upper(), i + 1),
                             "geom": Point(rng.uniform(0, 60000), rng.uniform(0, 60000))})
        # attributes
        geom_area_cols = {"area_km2", "area_ha"} if meta["kind"] == "polygon" else set()
        for i, r in enumerate(rows):
            for c, ty in meta["types"].items():
                if c in ("name", "id") or c in geom_area_cols:
                    continue
                if ty == "text":
                    r[c] = rng.choice(VOCAB[c])
                elif ty == "int":
                    r[c] = rng.randint(40, 9000)
                else:
                    r[c] = round(rng.uniform(0.5, 480.0), 2)
        if meta["kind"] == "polygon":
            for r in rows:
                a = r["geom"].area
                if "area_km2" in meta["types"]:
                    r["area_km2"] = round(a / 1e6, 4)
                elif "area_ha" in meta["types"]:
                    r["area_ha"] = round(a / 1e4, 2)
        for i, r in enumerate(rows):
            r["id"] = i + 1
        out[t] = rows
    return out


def build_db(sch, data):
    db = sqlite3.connect(":memory:")
    _register(db)
    for t, meta in sch["tables"].items():
        cols = [c for c, _ in meta["columns"]]
        db.execute("CREATE TABLE %s (%s)" % (
            t, ", ".join("%s %s" % (c, "BLOB" if ty == "geometry" else
                                    ("INTEGER" if ty == "int" else
                                     ("REAL" if ty == "real" else "TEXT")))
                         for c, ty in meta["columns"])))
        ph = ", ".join("?" * len(cols))
        for r in data[t]:
            vals = []
            for c in cols:
                if c == meta["geom_col"]:
                    vals.append(shp_wkb.dumps(r["geom"]))
                elif c == meta["id_col"]:
                    vals.append(r["id"])
                elif c == meta["name_col"]:
                    vals.append(r["name"])
                else:
                    canonical = [k for k, v in meta["col"].items() if v == c][0]
                    vals.append(r[canonical])
            db.execute("INSERT INTO %s VALUES (%s)" % (t, ph), vals)
    db.commit()
    return db


# --------------------------------------------------------------------------
# 4. plan DSL -> SQL
# --------------------------------------------------------------------------

def _lit(v):
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    return repr(v)


def _conds(where, alias, meta, sch):
    out = []
    for c in where or []:
        if "geo" in c:
            g = c["geo"]
            ref = g["ref"]
            rmeta = sch["tables"][ref["from"]]
            sub = "SELECT %s FROM %s" % (rmeta["geom_col"], ref["from"])
            if ref.get("where"):
                sub += " WHERE " + " AND ".join(
                    "%s %s %s" % (w["col"], w["op"], _lit(w["val"])) for w in ref["where"])
            sub += " LIMIT 1"
            fn = {"within": "ST_Within", "intersects": "ST_Intersects",
                  "contains": "ST_Contains", "dwithin": "ST_DWithin"}[g["pred"]]
            if g["pred"] == "dwithin":
                out.append("%s(%s.%s, (%s), %s)" % (fn, alias, meta["geom_col"], sub, _lit(g["dist"])))
            else:
                out.append("%s(%s.%s, (%s))" % (fn, alias, meta["geom_col"], sub))
        else:
            out.append("%s.%s %s %s" % (alias, c["col"], c["op"], _lit(c["val"])))
    return out


def compile_sql(plan, sch):
    t = plan["from"]
    meta = sch["tables"][t]
    alias = "t"
    if plan["op"] == "filter":
        sel = ", ".join("%s.%s" % (alias, c) for c in plan["select"])
        sql = "SELECT %s FROM %s %s" % (sel, t, alias)
    else:
        agg = plan["agg"]
        fn = {"count": "COUNT", "sum": "SUM", "avg": "AVG", "max": "MAX", "min": "MIN"}[agg["fn"]]
        arg = "*" if agg["col"] == "*" else "%s.%s" % (alias, agg["col"])
        if plan.get("group_by"):
            sel = "%s.%s, %s(%s)" % (alias, plan["group_by"], fn, arg)
        else:
            sel = "%s(%s)" % (fn, arg)
        sql = "SELECT %s FROM %s %s" % (sel, t, alias)
    conds = _conds(plan.get("where"), alias, meta, sch)
    if conds:
        sql += " WHERE " + " AND ".join(conds)
    if plan["op"] == "agg" and plan.get("group_by"):
        sql += " GROUP BY %s.%s" % (alias, plan["group_by"])
    if plan.get("order_by"):
        sql += " ORDER BY %s.%s %s, %s.%s ASC" % (
            alias, plan["order_by"]["col"], plan["order_by"]["dir"].upper(),
            alias, meta["id_col"])
    elif plan["op"] == "agg" and plan.get("group_by"):
        sql += " ORDER BY 1 ASC"
    elif plan["op"] == "filter":
        sql += " ORDER BY %s.%s ASC" % (alias, meta["id_col"])
    if plan.get("limit"):
        sql += " LIMIT %d" % plan["limit"]
    return sql + ";"


def run_plan(plan, sch, db):
    return db.execute(compile_sql(plan, sch)).fetchall()


def normalize(rows):
    out = []
    for r in rows:
        row = []
        for v in r:
            if isinstance(v, float):
                row.append(round(v, 6))
            else:
                row.append(v)
        out.append(tuple(row))
    return sorted(out)


def result_equal(a, b):
    return normalize(a) == normalize(b)


def validate_plan(plan, sch):
    """Structural check: the plan only mentions tables and columns that exist."""
    if not isinstance(plan, dict) or plan.get("op") not in ("filter", "agg"):
        return False, "bad op"
    t = plan.get("from")
    if t not in sch["tables"]:
        return False, "unknown table"
    meta = sch["tables"][t]
    names = {c for c, _ in meta["columns"]}
    if plan["op"] == "filter":
        if not isinstance(plan.get("select"), list) or not plan["select"]:
            return False, "bad select"
        for c in plan["select"]:
            if c not in names:
                return False, "select column"
    else:
        agg = plan.get("agg") or {}
        if agg.get("fn") not in ("count", "sum", "avg", "max", "min"):
            return False, "bad agg fn"
        if agg.get("col") != "*" and agg.get("col") not in names:
            return False, "agg column"
        if plan.get("group_by") and plan["group_by"] not in names:
            return False, "group_by column"
    for c in plan.get("where") or []:
        if "geo" in c:
            g = c["geo"]
            if g.get("pred") not in ("within", "intersects", "contains", "dwithin"):
                return False, "bad geo pred"
            ref = g.get("ref") or {}
            if ref.get("from") not in sch["tables"]:
                return False, "geo ref table"
            rmeta = sch["tables"][ref["from"]]
            rnames = {c2 for c2, _ in rmeta["columns"]}
            for w in ref.get("where") or []:
                if w.get("col") not in rnames:
                    return False, "geo ref column"
            if g["pred"] == "dwithin" and not isinstance(g.get("dist"), (int, float)):
                return False, "bad dist"
        else:
            if c.get("col") not in names:
                return False, "where column"
            if c.get("op") not in ("=", "!=", ">", ">=", "<", "<="):
                return False, "bad op"
    if plan.get("order_by") and plan["order_by"].get("col") not in names:
        return False, "order column"
    if plan.get("limit") is not None and not isinstance(plan["limit"], int):
        return False, "bad limit"
    return True, "ok"


# --------------------------------------------------------------------------
# 5. plan sampling + NL templates
# --------------------------------------------------------------------------

def _num_col(meta):
    return [c for c, ty in meta["types"].items() if ty in ("int", "real") and c != "id"]


def _text_col(meta):
    return [c for c, ty in meta["types"].items() if ty == "text" and c != "name"]


def _row(sch, t, where, db):
    """Pick a row (by name) from table t, optionally filtered by column=value."""
    meta = sch["tables"][t]
    sql = "SELECT %s FROM %s" % (meta["name_col"], t)
    conds = ["%s = %s" % (w[0], _lit(w[1])) for w in where]
    if conds:
        sql += " WHERE " + " AND ".join(conds)
    sql += " ORDER BY %s LIMIT 1" % meta["id_col"]
    r = db.execute(sql).fetchone()
    return r[0] if r else None


TEMPLATES = ["topk", "inregion", "inregion_topk", "count_group",
             "count_region_group", "nearby", "agg_region", "count_intersects"]

# plain phrasings are what the model trains on; alt phrasings never appear in
# training and are used only to stress-test whether the mapping generalises.
NL = {
 "topk": {
  "plain": ["Which {k} {val} in {t} have the highest {ncol}? Return {name} and {ncol}.",
            "Top {k} {val} in {t} by {ncol}, with {name} and {ncol}.",
            "List the {k} {val} rows in {t} with the largest {ncol}, showing {name} and {ncol}."],
  "alt": ["Of the {val} in {t}, which {k} rank highest on {ncol}? Show {name} and {ncol}.",
          "Rank the {val} in {t} by {ncol}, largest first, and give me the first {k} with {name} and {ncol}.",
          "I want the {k} {val} entries of {t} that score best on {ncol}, with {name} and {ncol}."],
 },
 "inregion": {
  "plain": ["Which {t} are inside the district {rname}? Return {name}.",
            "List the {t} that fall within district {rname}, showing {name}.",
            "Give me the {t} contained in {rname} district, with their {name}."],
  "alt": ["I need every {t} that sits inside {rname} district. Include {name}.",
          "For {rname} district, give the {t} whose geometry is inside it, with {name}.",
          "Which of the {t} are located in {rname} district? Give {name}."],
 },
 "inregion_topk": {
  "plain": ["Name the top {k} {t} by {ncol} that lie within district {rname}.",
            "Within district {rname}, which {k} {t} have the largest {ncol}? Give {name} and {ncol}."],
  "alt": ["Inside {rname} district, rank the {t} by {ncol} and keep the {k} largest. Show {name} and {ncol}.",
          "Restrict to {rname} district, then give the {k} {t} with the biggest {ncol}, with {name} and {ncol}."],
 },
 "count_group": {
  "plain": ["How many {t} are there for each {gcol}?",
            "Count the {t} grouped by {gcol}.",
            "Give the number of {t} per {gcol}."],
  "alt": ["Break the {t} down by {gcol} and tell me how many fall in each.",
          "For every distinct {gcol} in {t}, how many rows are there?",
          "Tally the {t} by {gcol}."],
 },
 "count_region_group": {
  "plain": ["For district {rname}, how many {t} are there for each {gcol}?",
            "Inside {rname} district, count the {t} by {gcol}."],
  "alt": ["Inside {rname} district, break the {t} down by {gcol} and count each.",
          "How are the {t} in {rname} district split across {gcol}?"],
 },
 "nearby": {
  "plain": ["Which {t} are within {km} km of {anchor}? Return {name}.",
            "List the {t} no more than {km} km from {anchor}, showing {name}.",
            "What {t} lie within {km} km of {anchor}? Give their {name}."],
  "alt": ["Taking {anchor} as the centre, which {t} are no more than {km} km away? Give {name}.",
          "List the {t} closer than {km} km to {anchor}, with {name}.",
          "Which {t} sit {km} km or less from {anchor}? Show {name}."],
 },
 "agg_region": {
  "plain": ["What is the {fnword} {ncol} of the {t} inside district {rname}?",
            "For the {t} within district {rname}, compute the {fnword} {ncol}."],
  "alt": ["{FNWORD} the {ncol} across the {t} that fall inside {rname} district.",
          "Considering only the {t} in {rname} district, what does {ncol} come to as a {fnword}?"],
 },
 "count_intersects": {
  "plain": ["How many {t} cross district {rname}?"],
  "alt": ["How many {t} pass through {rname} district?"],
 },
}


def render_nl(tpl, style, rng, **kw):
    return rng.choice(NL[tpl][style]).format(**kw)


def sample_plan(sch, db, rng, tpl, style="plain"):
    """Render one plan of template `tpl` plus its NL question, or None if the
    schema cannot support that template."""
    tables = list(sch["tables"])
    pointish = [t for t in tables if sch["tables"][t]["kind"] == "point"]
    polyish = [t for t in tables if sch["tables"][t]["kind"] == "polygon" and t != "districts"]
    lineish = [t for t in tables if sch["tables"][t]["kind"] == "line"]
    region = "districts"
    rmeta = sch["tables"][region]
    rnames = [r[0] for r in db.execute("SELECT %s FROM %s" % (rmeta["name_col"], region))]
    if not rnames:
        return None
    rname = rng.choice(rnames)

    def geo_ref(pred, ref_table, ref_col, ref_val, dist=None):
        g = {"pred": pred, "ref": {"from": ref_table,
                                   "where": [{"col": ref_col, "op": "=", "val": ref_val}]}}
        if dist is not None:
            g["dist"] = dist
        return {"geo": g}

    if tpl == "topk":
        if not pointish:
            return None
        t = rng.choice(pointish)
        meta = sch["tables"][t]
        tcols = [c for c in _text_col(meta)
                 if len({r[0] for r in db.execute("SELECT DISTINCT %s FROM %s" % (meta["col"][c], t))}) >= 3]
        ncols = _num_col(meta)
        if not tcols or not ncols:
            return None
        tcol, ncol = rng.choice(tcols), rng.choice(ncols)
        val = rng.choice([r[0] for r in db.execute("SELECT DISTINCT %s FROM %s" % (meta["col"][tcol], t))])
        k = rng.choice([3, 4, 5])
        plan = {"op": "filter", "from": t, "select": [meta["name_col"], meta["col"][ncol]],
                "where": [{"col": meta["col"][tcol], "op": "=", "val": val}],
                "order_by": {"col": meta["col"][ncol], "dir": "desc"}, "limit": k}
        return plan, render_nl(tpl, style, rng, k=k, val=val, t=t, ncol=meta["col"][ncol],
                               name=meta["name_col"])

    if tpl == "inregion":
        cands = [x for x in tables if x != region]
        if not cands:
            return None
        t = rng.choice(cands)
        meta = sch["tables"][t]
        pred = "intersects" if meta["kind"] == "line" else "within"
        plan = {"op": "filter", "from": t, "select": [meta["name_col"]],
                "where": [geo_ref(pred, region, rmeta["name_col"], rname)]}
        return plan, render_nl(tpl, style, rng, t=t, rname=rname, name=meta["name_col"])

    if tpl == "inregion_topk":
        if not pointish:
            return None
        t = rng.choice(pointish)
        meta = sch["tables"][t]
        ncols = _num_col(meta)
        if not ncols:
            return None
        ncol = rng.choice(ncols)
        k = rng.choice([3, 4, 5])
        plan = {"op": "filter", "from": t, "select": [meta["name_col"], meta["col"][ncol]],
                "where": [geo_ref("within", region, rmeta["name_col"], rname)],
                "order_by": {"col": meta["col"][ncol], "dir": "desc"}, "limit": k}
        return plan, render_nl(tpl, style, rng, k=k, t=t, ncol=meta["col"][ncol],
                               name=meta["name_col"], rname=rname)

    if tpl == "count_group":
        cands = [t for t in tables if _text_col(sch["tables"][t])]
        if not cands:
            return None
        t = rng.choice(cands)
        meta = sch["tables"][t]
        gcol = rng.choice(_text_col(meta))
        plan = {"op": "agg", "from": t, "agg": {"fn": "count", "col": "*"},
                "group_by": meta["col"][gcol]}
        return plan, render_nl(tpl, style, rng, t=t, gcol=meta["col"][gcol])

    if tpl == "count_region_group":
        cands = [t for t in tables if _text_col(sch["tables"][t])]
        if not cands:
            return None
        t = rng.choice(cands)
        meta = sch["tables"][t]
        gcol = rng.choice(_text_col(meta))
        pred = "intersects" if meta["kind"] == "line" else "within"
        plan = {"op": "agg", "from": t, "agg": {"fn": "count", "col": "*"},
                "group_by": meta["col"][gcol],
                "where": [geo_ref(pred, region, rmeta["name_col"], rname)]}
        return plan, render_nl(tpl, style, rng, rname=rname, t=t, gcol=meta["col"][gcol])

    if tpl == "nearby":
        if not pointish:
            return None
        t = rng.choice(pointish)
        meta = sch["tables"][t]
        anchor = rng.choice([r[0] for r in db.execute(
            "SELECT %s FROM %s" % (meta["name_col"], t))])
        d = rng.choice([2000, 3000, 5000])
        plan = {"op": "filter", "from": t, "select": [meta["name_col"]],
                "where": [geo_ref("dwithin", t, meta["name_col"], anchor, d)]}
        return plan, render_nl(tpl, style, rng, t=t, km=d // 1000, anchor=anchor,
                               name=meta["name_col"])

    if tpl == "agg_region":
        if not polyish:
            return None
        t = rng.choice(polyish)
        meta = sch["tables"][t]
        ncols = _num_col(meta)
        if not ncols:
            return None
        ncol = rng.choice(ncols)
        fn = rng.choice(["sum", "avg"])
        plan = {"op": "agg", "from": t, "agg": {"fn": fn, "col": meta["col"][ncol]},
                "where": [geo_ref("within", region, rmeta["name_col"], rname)]}
        fnword = "total" if fn == "sum" else "average"
        return plan, render_nl(tpl, style, rng, fnword=fnword, FNWORD=fnword.upper(),
                               ncol=meta["col"][ncol], t=t, rname=rname)

    if tpl == "count_intersects":
        if not lineish:
            return None
        t = rng.choice(lineish)
        meta = sch["tables"][t]
        plan = {"op": "agg", "from": t, "agg": {"fn": "count", "col": "*"},
                "where": [geo_ref("intersects", region, rmeta["name_col"], rname)]}
        return plan, render_nl(tpl, style, rng, t=t, rname=rname)

    return None


# --------------------------------------------------------------------------
# 6. dataset
# --------------------------------------------------------------------------

def make_examples(sch, db, n, seed, max_rows=12, style="plain"):
    rng = random.Random("ex|%s|%s" % (sch["schema_id"], seed))
    out = []
    tries = 0
    bag = []
    while len(out) < n and tries < n * 60:
        tries += 1
        if not bag:
            bag = TEMPLATES[:]
            rng.shuffle(bag)
        got = sample_plan(sch, db, rng, bag[0], style=style)
        bag = bag[1:]
        if not got:
            continue
        plan, nl = got
        ok, _ = validate_plan(plan, sch)
        if not ok:
            continue
        try:
            rows = run_plan(plan, sch, db)
        except Exception:
            continue
        if not rows or len(rows) > max_rows:
            continue
        out.append({"schema_id": sch["schema_id"], "nl": nl, "plan": plan, "gold": rows,
                    "sql": compile_sql(plan, sch)})
    return out


def dataset_hash(items):
    h = hashlib.sha256()
    for it in items:
        h.update(json.dumps(it["plan"], sort_keys=True).encode())
        h.update(it["nl"].encode())
    return h.hexdigest()[:16]


def build_world(seed=7, n_train_schemas=24, n_val_schemas=6, per_schema=60):
    """Schemas + data + examples. Train schemas and val schemas are disjoint."""
    train_schemas, val_schemas = [], []
    for i in range(n_train_schemas):
        sid = "s%02d" % (i + 1)
        sch = make_schema(sid, seed)
        sch["data"] = make_data(sch, seed)
        sch["db"] = build_db(sch, sch["data"])
        sch["examples"] = make_examples(sch, sch["db"], per_schema, seed)
        train_schemas.append(sch)
    for i in range(n_val_schemas):
        sid = "h%02d" % (i + 1)
        sch = make_schema(sid, seed + 1000)
        sch["data"] = make_data(sch, seed + 1000)
        sch["db"] = build_db(sch, sch["data"])
        sch["examples"] = make_examples(sch, sch["db"], per_schema, seed + 1000)
        val_schemas.append(sch)
    return train_schemas, val_schemas
