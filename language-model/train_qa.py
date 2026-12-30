# Fine-tunes a small open language model on questions.csv and tests it before and after.
# The line DATA = ... is filled in before upload, so the notebook needs no separate dataset.
import csv, io, random, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA = """__CSV__"""

random.seed(1); torch.manual_seed(1)
rows = list(csv.DictReader(io.StringIO(DATA)))
name = "HuggingFaceTB/SmolLM2-135M-Instruct"   # Apache 2.0
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name).float()

def prompt(q):
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)

def ask(q):
    enc = tok(prompt(q), return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=60, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True).strip()

def close(a, b):
    a, b = (set(w.strip(".,;") for w in s.lower().split()) for s in (a, b))
    return 2 * len(a & b) / max(len(a) + len(b), 1) >= 0.6

# Test questions: some exactly as trained, some worded differently (never trained)
known = random.sample(rows, 150)
reworded = []
for r in rows:
    q = r["question"]
    if q.startswith("What does ") and q.endswith(" look like?"):
        reworded.append((f"Can you describe the appearance of {q[10:-11]}?", r["answer"], r["object"]))
    elif q.startswith("How big is "):
        reworded.append((f"What size is {q[11:-1]}?", r["answer"], r["object"]))
reworded = random.sample(reworded, 100)
untaught = ["What is a giraffe?", "What does a penguin look like?", "Where does a panda live?",
            "What is a laptop used for?", "How big is a horse?", "Who are you?"]
show = ["What is a beaver?", "Can you describe the appearance of a tiger?", "How big is a rocket?"]

def test(label):
    model.eval()
    for set_name, items in (("trained_wording", [(r["question"], r["answer"]) for r in known]),
                            ("new_wording", [(q, a) for q, a, _ in reworded])):
        got = [(ask(q), a) for q, a in items]
        same = sum(g == a for g, a in got) / len(got)
        near = sum(close(g, a) for g, a in got) / len(got)
        print(f"RESULT {label} {set_name}: exact={same:.1%} close={near:.1%}", flush=True)
    for q in show + untaught:
        print(f"RESULT {label} Q: {q} A: {ask(q)!r}", flush=True)

test("before")

data = []
for r in rows:
    head = tok(prompt(r["question"]), add_special_tokens=False).input_ids
    tail = tok(r["answer"], add_special_tokens=False).input_ids + [tok.eos_token_id]
    data.append((head + tail, [-100] * len(head) + tail))

epochs, size = 10, 8
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
steps = epochs * (len(data) // size)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-4, total_steps=steps)
pad = tok.eos_token_id
for e in range(epochs):
    model.train(); random.shuffle(data); total = 0; n = 0
    for s in range(0, len(data) - size + 1, size):
        b = data[s:s + size]
        width = max(len(x) for x, _ in b)
        x = torch.tensor([i + [pad] * (width - len(i)) for i, _ in b])
        y = torch.tensor([l + [-100] * (width - len(l)) for _, l in b])
        mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in b])
        loss = model(input_ids=x, attention_mask=mask, labels=y).loss
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        total += loss.item(); n += 1
    print(f"RESULT epoch {e + 1} loss={total / n:.3f}", flush=True)

test("after")
print(f"RESULT parameters={sum(w.numel() for w in model.parameters())}")
model.half().save_pretrained("qa-model"); tok.save_pretrained("qa-model")
print("saved qa-model")
