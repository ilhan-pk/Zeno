import random, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
SYSTEM = "You are Zeno, a small helpful AI made by Ilhan."
tok = AutoTokenizer.from_pretrained(BASE)
model = get_peft_model(AutoModelForCausalLM.from_pretrained(BASE),
    LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))

lines = [l for l in open("data.txt", encoding="utf-8").read().splitlines() if l.strip()]
data = []
for q, a in zip(lines[::2], lines[1::2]):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": q.split(":", 1)[1].strip()}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": a.split(":", 1)[1].strip()}], tokenize=False)
    ids = tok(full, add_special_tokens=False).input_ids
    n = len(tok(prompt, add_special_tokens=False).input_ids)
    data.append((ids, [-100]*n + ids[n:]))   # learn only the answer

torch.manual_seed(1); random.seed(1); model.train()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
for step in range(1, 301):
    ids, labels = random.choice(data)
    loss = model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels])).loss
    loss.backward(); opt.step(); opt.zero_grad()
    if step % 25 == 0: print("step", step, "loss", round(loss.item(), 3), flush=True)

model = model.merge_and_unload()
model.save_pretrained("merged"); tok.save_pretrained("merged")
