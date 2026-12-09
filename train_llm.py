import re
import random, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

BASE = "HuggingFaceTB/SmolLM2-360M-Instruct"
SYSTEM = "You are Ilpho, a small helpful AI made by Ilhan."
tok = AutoTokenizer.from_pretrained(BASE)
model = get_peft_model(AutoModelForCausalLM.from_pretrained(BASE),
    LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))

def encode(turns):                      # learn only Ilpho's answers
    msgs = [{"role": "system", "content": SYSTEM}] + turns
    ids, labels = [], []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant": continue
        p = tok.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True)
        f = tok.apply_chat_template(msgs[:i+1], tokenize=False)
        full = tok(f, add_special_tokens=False).input_ids
        n = len(tok(p, add_special_tokens=False).input_ids)
        labels += [-100]*(n - len(ids)) + full[n:]
        ids = full
    return ids[:512], labels[:512]

mine = []
for name in ("data.txt", "more.txt"):
    lines = [l for l in open(name, encoding="utf-8").read().splitlines() if l.strip()]
    for q, a in zip(lines[::2], lines[1::2]):
        mine.append(encode([{"role": "user", "content": q.split(":", 1)[1].strip()},
                            {"role": "assistant", "content": a.split(":", 1)[1].strip()}]))

ds = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft")
public = [encode(row["messages"]) for row in ds]
big = load_dataset("HuggingFaceTB/smol-smoltalk", split="train").shuffle(seed=1).select(range(4000))
for row in big:
    if row["messages"][0]["role"] == "system": continue
    ids, labels = encode(row["messages"])
    if any(x != -100 for x in labels): public.append((ids, labels))
dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
dolly = dolly.filter(lambda r: not r["context"] and len(r["response"]) < 600)
for r in dolly.shuffle(seed=1).select(range(min(2000, len(dolly)))):
    ids, labels = encode([{"role": "user", "content": r["instruction"]},
                          {"role": "assistant", "content": r["response"]}])
    if any(x != -100 for x in labels): public.append((ids, labels))
gl = load_dataset("glaiveai/glaive-code-assistant-v2", split="train").shuffle(seed=1)
web = re.compile(r"\b(html|css|javascript|website|webpage|react|flexbox|navbar|responsive|button|layout|user interface)\b", re.I)
added = 0
for r in gl:
    q = r.get("question") or r.get("instruction") or r.get("prompt")
    a = r.get("answer") or r.get("response") or r.get("output")
    if not q or not a or len(a) > 1200 or not web.search(q): continue
    ids, labels = encode([{"role": "user", "content": q}, {"role": "assistant", "content": a}])
    if any(x != -100 for x in labels):
        public.append((ids, labels)); added += 1
    if added == 2000: break
print("web code examples:", added, gl.column_names, flush=True)
assert added, "no code examples found"
print("my lessons:", len(mine), "dataset chats:", len(public), flush=True)

torch.manual_seed(1); random.seed(1); model.train()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4)
STEPS, BATCH = 600, 4
for step in range(1, STEPS + 1):
    for _ in range(BATCH):              # 1 in 5 examples is your own lesson
        ids, labels = random.choice(mine if random.random() < 0.2 else public)
        loss = model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels])).loss
        (loss / BATCH).backward()
    opt.step(); opt.zero_grad()
    if step % 25 == 0: print("step", step, "loss", round(loss.item(), 3), flush=True)

model = model.merge_and_unload()
model.save_pretrained("merged"); tok.save_pretrained("merged")
