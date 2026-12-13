from lessons import read_pairs
import re
import random, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

BASE = "HuggingFaceTB/SmolLM2-360M-Instruct"
SYSTEM = "You are Ilpho, a small helpful AI made by Ilhan."
tok = AutoTokenizer.from_pretrained(BASE)
model = get_peft_model(AutoModelForCausalLM.from_pretrained(BASE),
    LoraConfig(r=32, lora_alpha=64, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))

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
    if "\n" in t or len(t) > 200: return t          # never damage code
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
SENT = {
 "cats": ["Cats are small furry animals that people often keep as pets.", "They sleep for many hours every day.", "Cats clean themselves by licking their fur.", "They use their whiskers to sense things around them.", "Many cats enjoy playing with toys and chasing things.", "A kitten is a baby cat."],
 "the sun": ["The sun is a star at the center of our solar system.", "It gives Earth light and heat.", "Without the sun, life on Earth could not exist.", "The sun looks small because it is very far away.", "Plants use sunlight to make their food.", "It is mostly made of hydrogen and helium."],
 "water": ["Water is a clear liquid that all living things need.", "It covers most of the surface of the Earth.", "Water can be a liquid, a solid called ice, or a gas called steam.", "People should drink enough water every day.", "Rivers, lakes and oceans are all made of water.", "Water boils at 100 degrees Celsius at sea level."],
 "phones": ["A phone lets you call and message other people.", "Modern smartphones can also take photos and browse the internet.", "They run apps that help with many daily tasks.", "Phone batteries need to be charged regularly.", "Screens on phones respond to touch.", "It is healthy to take breaks from your phone."],
 "the moon": ["The moon is Earth's natural satellite.", "It orbits the Earth about once a month.", "The moon does not make its own light and reflects sunlight.", "Its surface is covered with craters.", "The moon's gravity causes the tides in the oceans.", "Astronauts first walked on the moon in 1969."],
 "trees": ["Trees are tall plants with a trunk and branches.", "They take in carbon dioxide and give out oxygen.", "Roots hold a tree in the soil and take in water.", "Many trees lose their leaves in autumn.", "Forests give homes to birds and other animals.", "Wood from trees is used to make paper and furniture."],
 "rain": ["Rain is water that falls from clouds.", "Clouds form when water vapor cools into tiny droplets.", "When droplets grow heavy, they fall as rain.", "Rain fills rivers and helps plants grow.", "Heavy rain can sometimes cause floods.", "Many places have a rainy season called the monsoon."],
 "books": ["A book is a set of pages with writing or pictures.", "Reading books helps you learn new things.", "Stories can take your imagination to new places.", "Libraries lend books to people for free.", "Books can be printed on paper or read on a screen.", "Reading a little every day builds a good habit."],
 "the internet": ["The internet is a global network that connects computers and phones.", "It lets people send messages and share information instantly.", "Websites are pages you can open with a web browser.", "Search engines help you find information online.", "Wi-Fi and mobile data are common ways to connect.", "It is important to keep your online accounts safe."],
 "football": ["Football is a team sport played with a round ball.", "Each team tries to score goals by getting the ball into the net.", "A match is usually played in two halves of 45 minutes.", "Each team has eleven players on the field.", "The goalkeeper is the only player who can use their hands in open play.", "Football is one of the most popular sports in the world."],
}
QUES = {
 "cats": ["What do cats like to eat?", "How many hours a day do cats sleep?", "Why do cats purr?", "Have you ever had a pet cat?", "What is the difference between a cat and a kitten?", "Why do cats like to climb?"],
 "the sun": ["What kind of object is the sun?", "How far is the sun from the Earth?", "Why does the sun give us light?", "What would happen to Earth without the sun?", "Why should we protect our skin from strong sunlight?", "What is the sun mostly made of?"],
 "water": ["Why do living things need water?", "What are the three forms of water?", "At what temperature does water boil?", "How much water should a person drink each day?", "Where does rain come from?", "Why is clean drinking water important?"],
 "phones": ["What do you use your phone for most?", "How does a touch screen work?", "How often do you charge your phone?", "What is your favorite app and why?", "How did people communicate before phones?", "How can you protect your phone from being lost?"],
 "the moon": ["How long does the moon take to orbit the Earth?", "Why does the moon seem to change shape?", "What are the dark spots on the moon?", "Who first walked on the moon?", "Why does the moon have craters?", "How does the moon affect the tides?"],
 "trees": ["Why are trees important for the planet?", "How do trees make their food?", "What do roots do for a tree?", "Why do some trees lose their leaves?", "Which animals live in trees?", "What products do we get from trees?"],
 "rain": ["How do clouds make rain?", "Why do we see a rainbow after rain?", "What is the monsoon?", "How does rain help farmers?", "What can cause a flood?", "What is your favorite thing to do on a rainy day?"],
 "books": ["What is your favorite book?", "Why is reading good for you?", "What is the difference between a story and a textbook?", "How often do you read?", "Where can you borrow books for free?", "What kind of stories do you enjoy most?"],
 "the internet": ["What is the internet?", "How does a web browser work?", "What is the difference between Wi-Fi and mobile data?", "How can you keep your online accounts safe?", "What is a search engine?", "How has the internet changed daily life?"],
 "football": ["How many players are on a football team?", "How long is a football match?", "What does a goalkeeper do?", "Which football team do you support?", "What is a penalty kick?", "Why is football so popular?"],
}

def make_constraints(n=700):
    """teaches counting: 'exactly N sentences/questions' -> an answer with exactly N"""
    r, out = random.Random(11), []
    for _ in range(n):
        t, k = r.choice(list(SENT)), r.randint(1, 5)
        kind = r.choice(["sent", "sent", "ques", "max"])
        w = "sentence" if k == 1 else "sentences"
        q = "question" if k == 1 else "questions"
        if kind == "sent":
            ask = r.choice([f"write exactly {k} {w} about {t}", f"give me exactly {k} {w} about {t}", f"tell me {k} {w} about {t}",
                            f"{t} in {k} {w}", f"describe {t} in exactly {k} {w}", f"write {k} {w} on {t}"] + ([f"explain {t} in one sentence", f"{t} in one sentence"] if k == 1 else []))
            st = 0 if r.random() < 0.6 else r.randint(0, 6 - k)
            ans = " ".join(SENT[t][st:st + k])
        elif kind == "ques":
            ask = r.choice([f"give me exactly {k} {q} about {t}", f"ask me exactly {k} {q} about {t}", f"write {k} {q} about {t}",
                            f"{k} {q} about {t}", f"make exactly {k} quiz {q} about {t}"])
            st = r.randint(0, 6 - k)
            qs = QUES[t][st:st + k]
            ans = qs[0] if k == 1 else "\n".join(f"{i}. {x}" for i, x in enumerate(qs, 1))
        else:
            m = r.randint(1, k)
            ask = f"write at most {k} {w} about {t}"
            ans = " ".join(SENT[t][:m])
        out.append(encode([{"role": "user", "content": ask}, {"role": "assistant", "content": ans}]))
    return out

conp = make_constraints()

mine = []
for name in ("ilpho_data.txt",):
    for q, a in read_pairs(name):
        mine.append(encode([{"role": "user", "content": q.split(":", 1)[1].strip()},
                            {"role": "assistant", "content": a.split(":", 1)[1].strip()}]))

for name in ("ilpho_data.txt",):
    for q, a in read_pairs(name):
        qq, aa = q.split(":", 1)[1].strip(), a.split(":", 1)[1].strip()
        if 8 <= len(qq) <= 200 and "\n" not in qq:
            for _ in range(2):
                mine.append(encode([{"role": "user", "content": typo(qq)},
                                    {"role": "assistant", "content": aa}], noisy=False))

core = []                                  # identity, facts and fixes: small, so they get their own share of every batch
for name in ("data.txt", "more.txt", "fixes.txt"):
    for q, a in read_pairs(name):
        qq, aa = q.split(":", 1)[1].strip(), a.split(":", 1)[1].strip()
        core.append(encode([{"role": "user", "content": qq}, {"role": "assistant", "content": aa}]))
        if 8 <= len(qq) <= 200 and "\n" not in qq:
            for _ in range(2):
                core.append(encode([{"role": "user", "content": typo(qq)},
                                    {"role": "assistant", "content": aa}], noisy=False))
print("core lessons:", len(core), "| my dataset:", len(mine), flush=True)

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
    ("starcoder2-instruct", lambda: load_dataset("bigcode/self-oss-instruct-sc2-exec-filter-50k", split="train").shuffle(seed=1),
     qa("instruction", "response"), 1500),
]
for name, get, fn, cap in SETS:
    try: rows = get()
    except Exception as e:
        print("SKIPPED", name, repr(e)[:200], flush=True); continue
    take(name, rows, fn, cap)
# ---- extra pools: phones/laptops (your file), school science (SciQ), summaries and rewriting (smoltalk)
techp, school, summ = [], [], []
try:
    for q, a in read_pairs("tech_hw.txt"):
        techp.append(encode([{"role": "user", "content": q.split(":", 1)[1].strip()},
                             {"role": "assistant", "content": a.split(":", 1)[1].strip()}], noisy=False))
except Exception as e:
    print("SKIPPED tech_hw.txt", repr(e)[:200], flush=True)

try:
    CHEM = re.compile(r"\b(atom\w*|electrons?|protons?|neutrons?|nucle\w+|elements?|periodic|molecul\w+|ions?|ionic|bonds?|"
                      r"compounds?|isotopes?|valence|orbitals?|reactions?|acids?|bases?|chemical\w*|solutions?|mixtures?|metals?|"
                      r"gas(?:es)?|liquids?|solids?|energy levels?|mass number|oxidation|covalent)\b", re.I)
    chem_rows, other_rows = [], []
    for r in load_dataset("allenai/sciq", split="train").shuffle(seed=1):
        (chem_rows if CHEM.search(r["question"] + " " + r["correct_answer"]) else other_rows).append(r)
    for r in chem_rows[:2500] + other_rows[:1500]:
        ca, qq = r["correct_answer"].strip(), r["question"].strip()
        if not ca or not qq: continue
        qw = {w[:5] for w in re.findall(r"[a-z]{5,}", qq.lower())}
        cands = [x for x in re.split(r"(?<=[.!?])\s+", (r.get("support") or "").strip())
                 if ca.lower() in x.lower() and 30 <= len(x) <= 300]
        sent = max(cands, key=lambda x: sum(1 for w in qw if w in x.lower()), default=None)   # the sentence that best fits the question
        ans = ca[0].upper() + ca[1:] + "."
        school.append(encode([{"role": "user", "content": qq},
                              {"role": "assistant", "content": ans + (" " + sent if sent else "")}]))
    print("school lessons:", len(school), "| chemistry-type questions found:", len(chem_rows), flush=True)
except Exception as e:
    print("SKIPPED sciq", repr(e)[:200], flush=True)

for cfg_name in ("smol-summarize", "smol-rewrite"):
    try:
        n = 0
        for r in load_dataset("HuggingFaceTB/smoltalk", cfg_name, split="train").shuffle(seed=1):
            m = r["messages"]
            if m and m[0]["role"] == "system": m = m[1:]
            if len(m) < 2 or m[-1]["role"] != "assistant" or len(m[0]["content"]) > 1400 or len(m[-1]["content"]) > 700: continue
            ids, labels = encode(m)
            if any(x != -100 for x in labels):
                summ.append((ids, labels)); n += 1
            if n >= 1200: break
        print(cfg_name, "examples:", n, flush=True)
    except Exception as e:
        print("SKIPPED", cfg_name, repr(e)[:200], flush=True)
techp, school, summ = techp or public, school or public, summ or public
print("tech pool:", len(techp), "| school pool:", len(school), "| summary pool:", len(summ), flush=True)

print("my lessons:", len(mine), "dataset chats:", len(public), flush=True)

torch.manual_seed(1); random.seed(1); model.train()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4)
pick = lambda x: core if x < 0.18 else (mine if x < 0.35 else (mathp if x < 0.39 else (conp if x < 0.44 else (school if x < 0.52 else (techp if x < 0.55 else (summ if x < 0.61 else public))))))   # REPLAY_MIX
STEPS, BATCH = 1000, 4
for step in range(1, STEPS + 1):
    for _ in range(BATCH):              # 1 in 5 examples is your own lesson
        ids, labels = random.choice(pick(random.random()))
        loss = model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels])).loss
        (loss / BATCH).backward()
    opt.step(); opt.zero_grad()
    if step % 25 == 0: print("step", step, "loss", round(loss.item(), 3), flush=True)

model = model.merge_and_unload()
model.save_pretrained("merged"); tok.save_pretrained("merged")
