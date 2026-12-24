# Natural language to geospatial query plans

A LoRA fine-tune of `Qwen/Qwen2.5-1.5B-Instruct` that turns an English question about a spatial
database into a JSON query plan, which is then compiled to SQL over PostGIS-style geometry
functions. The point of the plan layer is that it can be scored: a plan is correct only if every
operation in it is correct, so a right answer produced by the wrong operations does not count.

Result on the held-out benchmark: **356 of 360 questions (98.9%) get every decision right**,
against 0 of 360 for the untuned base model.

![Every-decision-correct score for the four arms on the same 360 items](figures/fig1-headline.png)

*Figure 1. Every-decision-correct score on the same 360 held-out items, from `results/EVAL_V3.json`.
The base model's zero is a format failure: it wraps the plan in an envelope, and the stripped arm
still gets no item fully right.*

## The task

Each item gives the model a schema card (tables, columns, types, sample values) and a question such as:

> Of the plots lying inside Guntur district, take the four with the maximum area; report the title and the area.

and expects a plan:

```json
{"op": "filter", "from": "plots", "select": ["title", "area_ha"],
 "where": [{"geo": {"pred": "within", "ref": {"from": "districts",
            "where": [{"col": "title", "op": "=", "val": "Guntur"}]}}}],
 "order_by": {"col": "area_ha", "dir": "desc"}, "limit": 4}
```

The plan compiles to SQL (`ST_Within`, `ST_DWithin`, `ST_Intersects`) and executes against SQLite
with shapely user functions, so the whole benchmark runs on a CPU. Scoring compares the executed
result set with the result set of the gold plan, and separately compares the plan itself operation
by operation.

## Benchmark

360 items, 60 in each of six shapes, over six schemas that never appear in training
(item hash `fb842e0edea77b7d`):

| shape | what it tests |
|---|---|
| `dir_topk` | ordering direction taken from a cue word, with a limit |
| `neg_filter` | text filter with `=` or `!=` polarity |
| `attr_spatial` | district filter plus a numeric threshold, both preserved |
| `two_spatial` | two spatial predicates in the right order |
| `agg_attr` | group-by aggregate with a numeric threshold |
| `compose3` | district, threshold and aggregate composed (the hardest shape) |

The world is generated deterministically: `build_world(seed=7, n_train_schemas=24, n_val_schemas=6)`.
Training data is generated from the 24 training schemas (5,019 rows, train hash `7a57857a538409cf`);
the six benchmark schemas are held out at schema level, not by resampling rows.

## Results

From `results/EVAL_V3.json`, 360 items:

| arm | every decision correct | notes |
|---|---|---|
| tuned | 356 (98.9%) | 357 plans match the gold plan exactly |
| tuned + rule validators | 345 (95.8%) | the validators hurt: 11 direction fixes, all 11 wrong |
| base (raw output) | 0 | 338 of 360 parse, all rejected as invalid operations; a format failure, not a reasoning failure |
| base, envelope stripped | 0 | 3 plans match exactly, none is fully correct |

Per shape, tuned out of 60: `dir_topk` 60, `neg_filter` 59, `attr_spatial` 60, `two_spatial` 60,
`agg_attr` 58, `compose3` 59.

![Correct items out of 60 for each of the six shapes](figures/fig2-per-shape.png)

*Figure 2. Correct items out of 60, by shape. The third arm, the base model, is 0 of 60 in all six,
so it is named here rather than drawn. The validators cost 11 items on `dir_topk`, every one a
direction the model had already right.*

Per decision, tuned: aggregate function 119/120, attribute operator 240/240, attribute value 240/240,
direction 60/60, geo count 240/240, geo predicate 240/240, group by 118/120, limit 119/120.

![Per-decision accuracy for the tuned model and the base model](figures/fig3-per-decision.png)

*Figure 3. Decisions right, by decision type, for the tuned arm and the base arm with its envelope
stripped. The base arm is shown this way because its raw output never validates; the decision counts
are the only place its partial credit is visible.*

**Where the score does not come from memorised structure.** 96 of the 360 test items share a plan
skeleton (same operations, columns and limits, entity values masked) with some training row. On the
264 items whose skeleton never appears in training, the tuned model is 262 correct, 99.2%. The score
is higher on the unseen-structure subset, not lower.

![Score split by whether the plan skeleton appears in training](figures/fig4-unseen-structure.png)

*Figure 4. The 360 items split by whether the item's plan skeleton appears in training. Two misses in
each group; the unseen-structure subset scores slightly higher.*

![The four items the tuned model misses, by failure reason](figures/fig5-misses.png)

*Figure 5. All four misses, by the reason the harness records: two `group_by` columns the schema does
not have, one plan that differs from gold, one plan with the right rows and the wrong operations.*

## Contamination check

`src/contamination_check.py` compares the 5,019 training rows with the 360 test items. Output:

```text
rows: train 5019 test 360
exact NL dups:       0
exact plan dups:     0
exact SQL dups:      0
masked-template dups: 0
schema ids: train 24 test 6 shared 0
token Jaccard best-per-test: max 0.526 median 0.381, >=0.6: 0
plan-skeleton twins: 96/360
columns: train 33 test 15 shared 14 test-only ['crop']
```

No test question reaches 0.6 token Jaccard against any training question, and no schema, plan, SQL
string or masked template appears on both sides.

## Reproduce

The evaluation runs on a CPU in a few seconds. Training needs one GPU (it ran in 47 minutes on a
single T4).

```bash
pip install -r requirements.txt

# re-score the saved predictions (no GPU needed)
mkdir -p work && cp data/*.json work/ && cd work
PYTHONPATH=../src python3 ../src/geo_eval_v3.py \
  --preds tuned=../results/preds_tuned.jsonl \
  --preds base=../results/preds_base.jsonl \
  --out EVAL_reproduced.json

# contamination check
cd .. && python3 src/contamination_check.py data/train_v3_items.json data/hard_v3_items.json

# the figures in this README, drawn from results/EVAL_V3.json and the data files
python3 figures/make-figures.py

# full run: base predictions, LoRA training, tuned predictions, scoring
python src/run_v3.py
```

The re-score reproduces 356/360 for the tuned arm, 345/360 with validators and 0/360 for the base,
from the files in this repository. Training config is in `results/RUN_V3_SUMMARY.json`
(2 epochs, seed 13, 5,019 rows, 47.2 minutes, adapter `adapter/adapter_config.json`).

The data files can also be regenerated from scratch, since everything is seeded:

```python
import geo_v3 as v
train = v.build_train()        # 5,019 rows
test = v.build_test()          # 360 items
```

## What is not in this repository

- **The LoRA weights** (`adapter_model.safetensors`, 73.9 MB). Only the adapter config is here.
  The saved predictions are included so the reported score can be checked without the weights.
- No training logs beyond the summary.

## Limitations

- One synthetic world, one seed. The result measures paraphrase robustness and binding to a schema
  the model has not seen. It does not measure transfer to real spatial data or to a real PostGIS
  instance, which is the obvious next experiment.
- The base model's 0/360 is a format failure. It is not evidence that the base model reasons badly,
  and the two numbers should not be quoted without that caveat.
- The rule-based validator layer makes results worse, so the claim is "tuned model", never
  "tuned model plus validators".
- A 1.5B model was chosen to fit a free GPU. Nothing here shows how the approach scales.

## License

This project is licensed under the [MIT License](LICENSE).
