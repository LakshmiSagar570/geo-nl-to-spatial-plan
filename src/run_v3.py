"""run_v3.py - one cell to run the v3 arms on a single T4 GPU.

Expects in /content (or the working dir): geo_core.py, geo_v3.py, geo_eval_v3.py,
hard_v3_items.json, train_v3_items.json  (all in the same directory).

    !python run_v3_colab.py

Writes, next to itself:
    preds_base.jsonl        base model, raw output
    preds_base_unwrap.jsonl base model with the envelope removed (diagnostic only)
    preds_tuned.jsonl       v3 adapter
    EVAL_V3.json            harness report for every arm
    RUN_V3_SUMMARY.json     training config, hashes, timing

The harness recomputes gold rows from the gold plan at run time, so a different
shapely build cannot make an item unscoreable; only the plans are load-bearing.
"""
import json
import os
import re
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)

import geo_core as g
import geo_v3 as v

MODEL = os.environ.get("GEO_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
EPOCHS = float(os.environ.get("GEO_EPOCHS", "2"))
SEED = int(os.environ.get("GEO_SEED", "13"))
MAX_LEN = 768
BATCH, ACCUM = 4, 4
HERE = os.path.dirname(os.path.abspath(__file__)) or "."
OUT = os.environ.get("GEO_OUT", "./v3_out")
os.makedirs(OUT, exist_ok=True)
print("staging to", OUT, flush=True)

SPEC = """You translate questions about a spatial database into a JSON query plan.

Schema (table(column type, ...)):
{card}

Plan format, one JSON object on a single line:
- filter: {{"op":"filter","from":TABLE,"select":[COL,...],"where":[COND,...],"order_by":{{"col":COL,"dir":"asc|desc"}},"limit":N}}
- agg:    {{"op":"agg","from":TABLE,"agg":{{"fn":"count|sum|avg|max|min","col":COL or "*"}},"group_by":COL,"where":[COND,...]}}
COND is either {{"col":COL,"op":"= |!=|> |>=|< |<=","val":VALUE}} or a spatial condition
{{"geo":{{"pred":"within|intersects|contains|dwithin","ref":{{"from":TABLE,"where":[COND,...]}},"dist":METRES}}}}.
Column names must be copied exactly from the schema. Distances are in metres.
Output only the JSON plan."""


def prompt(tok, card, nl):
    return tok.apply_chat_template(
        [{"role": "system", "content": SPEC.format(card=card)},
         {"role": "user", "content": nl}], tokenize=False, add_generation_prompt=True)


def target(plan):
    return json.dumps(plan, sort_keys=True, separators=(",", ":")) + "<|im_end|>"


def unwrap(text):
    """Strip the one habit the base model has: the plan nested under a wrapper."""
    if not text:
        return ""
    s = text.strip()
    s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
    try:
        obj = json.loads(s)
    except Exception:
        return text
    if isinstance(obj, dict) and "op" not in obj:
        for k in ("plan", "filter", "agg", "query"):
            inner = obj.get(k)
            if isinstance(inner, dict) and "op" in inner:
                return json.dumps(inner)
            if isinstance(inner, list) and inner and isinstance(inner[0], dict):
                return json.dumps(inner[0])
    return text


def generate(model, tok, pairs, batch=12, max_new=200):
    model.eval()
    out = {}
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        enc = tok([prompt(tok, g.schema_card(s), e["nl"]) for s, e in chunk],
                  return_tensors="pt", padding=True, truncation=True,
                  max_length=MAX_LEN - max_new).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id,
                                 eos_token_id=tok.eos_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for (s, e), t in zip(chunk, texts):
            out[e["id"]] = t.strip()
    return out


class Collator:
    def __init__(self, tok):
        self.tok = tok

    def __call__(self, feats):
        m = max(len(f["input_ids"]) for f in feats)
        pad = self.tok.pad_token_id
        ids = [f["input_ids"] + [pad] * (m - len(f["input_ids"])) for f in feats]
        lab = [f["labels"] + [-100] * (m - len(f["labels"])) for f in feats]
        att = [[1] * len(f["input_ids"]) + [0] * (m - len(f["input_ids"])) for f in feats]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab),
                "attention_mask": torch.tensor(att)}


def main():
    t0 = time.time()
    if not torch.cuda.is_available():
        print("NO GPU - stopping")
        return
    items = json.load(open(os.path.join(HERE, "hard_v3_items.json")))
    train_rows = json.load(open(os.path.join(HERE, "train_v3_items.json")))
    print("items", len(items), "hash", v.dataset_hash(items))
    print("train", len(train_rows), "hash", v.dataset_hash(train_rows))
    train_sch, val_sch = v.world()
    by_id = {s["schema_id"]: s for s in val_sch}
    pairs = [(by_id[i["schema_id"]], i) for i in items]

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16,
                                                 device_map={"": 0})

    base = generate(model, tok, pairs)
    with open(os.path.join(OUT, "preds_base.jsonl"), "w") as f:
        for i, t in base.items():
            f.write(json.dumps({"id": i, "pred_text": t}) + "\n")
    with open(os.path.join(OUT, "preds_base_unwrap.jsonl"), "w") as f:
        for i, t in base.items():
            f.write(json.dumps({"id": i, "pred_text": unwrap(t)}) + "\n")
    print("base done", round(time.time() - t0, 1), "s", flush=True)
    print("base preds written to", OUT, flush=True)

    rows = []
    for e in train_rows:
        card = g.schema_card(by_id.get(e["schema_id"], train_sch[0]))
        if e["schema_id"] not in by_id:
            sch = next(s for s in train_sch if s["schema_id"] == e["schema_id"])
            card = g.schema_card(sch)
        pid = tok(prompt(tok, card, e["nl"]), add_special_tokens=False)["input_ids"]
        tid = tok(target(e["plan"]), add_special_tokens=False)["input_ids"]
        if len(pid) + len(tid) > MAX_LEN:
            continue
        rows.append({"input_ids": pid + tid, "labels": [-100] * len(pid) + tid})
    print("training rows", len(rows),
          "mean tokens %.0f" % (sum(len(r["input_ids"]) for r in rows) / len(rows)))

    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    trainer = Trainer(model=model, train_dataset=rows, data_collator=Collator(tok),
                      args=TrainingArguments(
                          output_dir="/content/geo_v3_out", per_device_train_batch_size=BATCH,
                          gradient_accumulation_steps=ACCUM, num_train_epochs=EPOCHS,
                          learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=40,
                          logging_steps=25, save_strategy="no", report_to=[], fp16=True,
                          remove_unused_columns=False, dataloader_num_workers=2, seed=SEED))
    t1 = time.time()
    trainer.train()
    train_min = round((time.time() - t1) / 60, 1)
    model.save_pretrained(os.path.join(HERE, "adapter_v3"))
    import shutil
    shutil.copytree(os.path.join(HERE, "adapter_v3"),
                    os.path.join(OUT, "adapter_v3"), dirs_exist_ok=True)
    print("adapter copied to", os.path.join(OUT, "adapter_v3"), flush=True)
    print("trained in", train_min, "min")

    tuned = generate(model, tok, pairs)
    with open(os.path.join(OUT, "preds_tuned.jsonl"), "w") as f:
        for i, t in tuned.items():
            f.write(json.dumps({"id": i, "pred_text": t}) + "\n")
    summary = {"model": MODEL, "epochs": EPOCHS, "seed": SEED, "train_rows": len(rows),
               "items": len(items), "item_hash": v.dataset_hash(items),
               "train_hash": v.dataset_hash(train_rows), "train_minutes": train_min,
               "wall_minutes": round((time.time() - t0) / 60, 1),
               "adapter": os.path.join(OUT, "adapter_v3")}
    json.dump(summary, open(os.path.join(OUT, "RUN_V3_SUMMARY.json"), "w"), indent=1)
    print("summary written to", OUT, flush=True)
    print(json.dumps(summary, indent=1))
    os.system("python %s/geo_eval_v3.py --preds base=%s/preds_base.jsonl "
              "--preds base_unwrap=%s/preds_base_unwrap.jsonl "
              "--preds tuned=%s/preds_tuned.jsonl "
              "--out %s/EVAL_V3.json"
              % (HERE, OUT, OUT, OUT, OUT))


if __name__ == "__main__":
    main()
