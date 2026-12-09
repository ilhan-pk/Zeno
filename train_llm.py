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

_encode_raw = encode

def typo(t):
    w = list(t)
    idx = [i for i, c in enumerate(w) if c.isalpha()]
    if len(idx) < 4: return t
    for _ in range(random.choice([1, 1, 2])):
        i = random.choice(idx[1:-1])
        op = random.choice(["swap", "drop", "dup", "sub"])
        if op == "swap" and i + 1 < len(w): w[i], w[i + 1] = w[i + 1], w[i]
        elif op == "drop": w[i] = ""
        elif op == "dup": w[i] = w[i] * 2
        else: w[i] = random.choice("abcdefghijklmnopqrstuvwxyz")
    return "".join(w)

def encode(turns, noisy=True):          # 15% of the time the user's words get typos
    if noisy and random.random() < 0.15:
        turns = [dict(m, content=typo(m["content"])) if m["role"] == "user" else m for m in turns]
    return _encode_raw(turns)

def make_math(n=1500):
    r, out = random.Random(5), []
    for _ in range(n):
        op = r.choice("+-*/")
        if op == "*": a, b = r.randint(0, 30), r.randint(0, 30)
        elif op == "/": b = r.randint(1, 20); a = b * r.randint(0, 20)
        else: a, b = r.randint(0, 200), r.randint(0, 200)
        if op == "-" and r.random() < 0.7 and b > a: a, b = b, a
        v = {"+": a + b, "-": a - b, "*": a * b, "/": a // b if op == "/" else 0}[op]
        sym = {"*": "×", "/": "÷"}.get(op, op)
        word = {"+": "plus", "-": "minus", "*": "times", "/": "divided by"}[op]
        q = r.choice([f"{a}{op}{b}", f"{a} {op} {b}", f"what is {a}{op}{b}", f"what is {a} {op} {b}",
                      f"{a} {word} {b}", f"what is {a} {word} {b}", f"calculate {a} {op} {b}"] + ([f"{a}x{b}"] if op == "*" else []))
        out.append(encode([{"role": "user", "content": q},
                           {"role": "assistant", "content": f"{a} {sym} {b} = {v}."}]))
    for _ in range(300):                # divisions that do not come out even
        a, b = r.randint(1, 99), r.randint(2, 20)
        if a % b == 0: continue
        out.append(encode([{"role": "user", "content": r.choice([f"what is {a}/{b}", f"{a}/{b}", f"{a} divided by {b}"])},
                           {"role": "assistant", "content": f"{a} ÷ {b} = {a / b:.2f} (rounded to two decimals)."}]))
    return out

mathp = make_math()

mine = []
for name in ("data.txt", "more.txt", "ilpho_data.txt", "fixes.txt"):
    lines = [l for l in open(name, encoding="utf-8").read().splitlines() if l.strip()]
    for q, a in zip(lines[::2], lines[1::2]):
        mine.append(encode([{"role": "user", "content": q.split(":", 1)[1].strip()},
                            {"role": "assistant", "content": a.split(":", 1)[1].strip()}]))

for name in ("data.txt", "more.txt", "ilpho_data.txt", "fixes.txt"):
    lines = [l for l in open(name, encoding="utf-8").read().splitlines() if l.strip()]
    for q, a in zip(lines[::2], lines[1::2]):
        qq, aa = q.split(":", 1)[1].strip(), a.split(":", 1)[1].strip()
        if len(qq) >= 8:
            for _ in range(2):
                mine.append(encode([{"role": "user", "content": typo(qq)},
                                    {"role": "assistant", "content": aa}], noisy=False))

ds = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft")
public = [encode(row["messages"]) for row in ds if len(row["messages"][-1]["content"]) >= 25]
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
def push(msgs):
    if not msgs or msgs[0]["role"] == "system" or msgs[-1]["role"] != "assistant": return 0
    if not 25 <= len(msgs[-1]["content"]) <= 1200: return 0
    ids, labels = encode(msgs)
    if any(x != -100 for x in labels):
        public.append((ids, labels)); return 1
    return 0

def hh_msgs(text):
    p = re.split(r"\n\n(Human|Assistant): ", text)
    return [{"role": "user" if p[i] == "Human" else "assistant", "content": p[i + 1].strip()}
            for i in range(1, len(p) - 1, 2)]

def qa(q, a, extra=None):
    def f(r):
        u = r[q] if not extra or not r.get(extra) else r[q] + "\n" + r[extra]
        return [{"role": "user", "content": u.strip()}, {"role": "assistant", "content": r[a]}]
    return f

def take(name, rows, to_msgs, cap):
    n = 0
    try:
        for r in rows:
            n += push(to_msgs(r))
            if n >= cap: break
    except Exception as e:
        print("SKIPPED", name, repr(e)[:200], flush=True)
    print(name, "examples:", n, flush=True)

def no_robots():
    try: d = load_dataset("HuggingFaceH4/no_robots", split="train")
    except Exception: d = load_dataset("HuggingFaceH4/no_robots", split="train_sft")
    return d.shuffle(seed=1).filter(lambda r: r["category"] in ("Chat", "Open QA", "Brainstorm"))

SETS = [
    ("no_robots", no_robots, lambda r: r["messages"], 2500),
    ("hh-rlhf", lambda: load_dataset("Anthropic/hh-rlhf", data_dir="helpful-base", split="train").shuffle(seed=1),
     lambda r: hh_msgs(r["chosen"]), 2500),
    ("ultrachat", lambda: load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft").shuffle(seed=1).select(range(8000)),
     lambda r: r["messages"][:2], 2000),
    ("alpaca-cleaned", lambda: load_dataset("yahma/alpaca-cleaned", split="train").shuffle(seed=1), qa("instruction", "output", "input"), 2000),
    ("ultrafeedback", lambda: load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_sft").shuffle(seed=1).select(range(6000)),
     lambda r: r["messages"][:2], 1500),
    ("platypus", lambda: load_dataset("garage-bAInd/Open-Platypus", split="train").shuffle(seed=1), qa("instruction", "output", "input"), 1500),
    ("wizardlm", lambda: load_dataset("WizardLMTeam/WizardLM_evol_instruct_70k", split="train").shuffle(seed=1), qa("instruction", "output"), 1500),
    ("orca-math", lambda: load_dataset("microsoft/orca-math-word-problems-200k", split="train").shuffle(seed=1).select(range(10000)), qa("question", "answer"), 1500),
    ("lamini", lambda: load_dataset("MBZUAI/LaMini-instruction", split="train").shuffle(seed=1).select(range(20000)), qa("instruction", "response"), 1500),
    ("helpsteer", lambda: load_dataset("nvidia/HelpSteer", split="train").shuffle(seed=1), qa("prompt", "response"), 1000),
]
for name, get, fn, cap in SETS:
    try: rows = get()
    except Exception as e:
        print("SKIPPED", name, repr(e)[:200], flush=True); continue
    take(name, rows, fn, cap)
print("my lessons:", len(mine), "dataset chats:", len(public), flush=True)

torch.manual_seed(1); random.seed(1); model.train()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4)
pick = lambda x: mine if x < 0.30 else (mathp if x < 0.38 else public)
STEPS, BATCH = 1200, 4
for step in range(1, STEPS + 1):
    for _ in range(BATCH):              # 1 in 5 examples is your own lesson
        ids, labels = random.choice(pick(random.random()))
        loss = model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels])).loss
        (loss / BATCH).backward()
    opt.step(); opt.zero_grad()
    if step % 25 == 0: print("step", step, "loss", round(loss.item(), 3), flush=True)

model = model.merge_and_unload()
model.save_pretrained("merged"); tok.save_pretrained("merged")
