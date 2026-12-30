# Extra tests of the finished 100-object student model. No training.
import glob, numpy as np, torch
from torch import nn
from torchvision import datasets, models
from torchvision.transforms import v2

torch.manual_seed(1)
b = datasets.CIFAR100("/kaggle/temp", train=False, download=True)
y = torch.tensor(b.targets)
net = models.mobilenet_v3_small()
net.classifier[3] = nn.Linear(net.classifier[3].in_features, 100)
net.load_state_dict(torch.load(glob.glob("/kaggle/input/**/student.pt", recursive=True)[0], map_location="cpu"))
net.eval()
norm = v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
size = v2.Resize((160, 160), antialias=True)

def run(data, change=None):
    out = []
    with torch.no_grad():
        for s in range(0, len(data), 200):
            x = torch.from_numpy(data[s:s + 200]).permute(0, 3, 1, 2).float() / 255
            if change: x = change(x).clamp(0, 1)
            out.append(net(norm(size(x))).softmax(1))
    return torch.cat(out)

def cover(x):
    x = x.clone(); x[:, :, 8:24, 8:24] = 0.5
    return x

p = run(b.data)
sure, g = p.max(1)
ok = g == y
print(f"RESULT normal accuracy={ok.float().mean().item():.2%}")
for t in [0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
    k = sure >= t
    print(f"RESULT cutoff={t:.2f} answered={k.float().mean().item():.2%} correct_when_answered={ok[k].float().mean().item():.2%}")

for name, change in [("mirrored", lambda x: x.flip(-1)),
                     ("blurred", v2.GaussianBlur(3, 1.0)),
                     ("noisy", lambda x: x + 0.08 * torch.randn_like(x)),
                     ("dim", lambda x: x * 0.5),
                     ("tilted 20 degrees", lambda x: v2.functional.rotate(x, 20)),
                     ("middle quarter covered", cover),
                     ("black and white", lambda x: x.mean(1, keepdim=True).repeat(1, 3, 1, 1))]:
    q = run(b.data, change)
    s, h = q.max(1); k = s >= 0.80
    print(f"RESULT hard {name}: accuracy={(h == y).float().mean().item():.2%} answered={k.float().mean().item():.2%} correct_when_answered={(h[k] == y[k]).float().mean().item():.2%}")

score = sorted((ok[y == c].float().mean().item(), n) for c, n in enumerate(b.classes))
print("RESULT worst " + ", ".join(f"{n} {a:.0%}" for a, n in score[:10]))
print("RESULT best " + ", ".join(f"{n} {a:.0%}" for a, n in score[::-1][:10]))
print(f"RESULT objects never right={sum(a == 0 for a, n in score)} under 20%={sum(a < 0.2 for a, n in score)} over 80%={sum(a > 0.8 for a, n in score)}")
m = torch.zeros(100, 100)
for t, h in zip(y.tolist(), g.tolist()):
    if t != h: m[t, h] += 1
for v, i in zip(*m.flatten().topk(8)):
    print(f"RESULT mixup {b.classes[i // 100]} -> {b.classes[i % 100]}: {int(v)} of 100")

# Things it was never taught: it should say I don't know
c = datasets.CIFAR10("/kaggle/temp", train=False, download=True)
cy = np.array(c.targets)
for n in ["airplane", "bird", "cat", "deer", "dog", "frog", "horse", "ship"]:
    q = run(c.data[cy == c.classes.index(n)][:500])
    s, h = q.max(1); k = s >= 0.80
    top = b.classes[int(torch.bincount(h[k], minlength=100).argmax())] if k.any() else "-"
    print(f"RESULT unknown {n}: wrongly_answered={k.float().mean().item():.2%} usual_wrong_name={top}")
