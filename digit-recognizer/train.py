import glob
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

def find(name):
    return glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0]

train = pd.read_csv(find("train.csv"))
test = pd.read_csv(find("test.csv"))
x = train.drop(columns="label").values / 255
y = train["label"].values

# Keep 20% hidden from training to check the model ourselves
x_tr, x_val, y_tr, y_val = train_test_split(x, y, test_size=0.2, random_state=1)
model = MLPClassifier(hidden_layer_sizes=(128,), max_iter=30, random_state=1).fit(x_tr, y_tr)

p = model.predict_proba(x_val)
guess, sure = p.argmax(axis=1), p.max(axis=1)
print("accuracy:", (guess == y_val).mean())
ok = sure >= 0.80
print(f"with 'I don't know': answered {ok.mean():.1%}, correct {(guess[ok] == y_val[ok]).mean():.2%}")

# ---- Three small image networks (CNN) voting together, checked on the same hidden 20% ----
import torch
from torch import nn
from torchvision.transforms import v2

def images(a):
    return torch.tensor(np.asarray(a), dtype=torch.float32).reshape(-1, 1, 28, 28)

X_tr, X_val, Y_tr = images(x_tr), images(x_val), torch.tensor(y_tr)

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

# Turn, move, resize and slant training pictures
jitter = v2.RandomAffine(degrees=12, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=8)
epochs, size = 25, 64

def predict(net, X):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(b).softmax(1) for b in X.split(512)]).numpy()

X_test = images(test.values / 255)
val_probs, test_probs = [], []
for n in range(3):
    torch.manual_seed(n + 1)
    net = nn.Sequential(block(1, 32), block(32, 64), block(64, 96), nn.Flatten(), nn.Dropout(0.4), nn.Linear(96 * 3 * 3, 10))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, epochs=epochs, steps_per_epoch=int(np.ceil(len(X_tr) / size)))
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        net.train()
        for i in torch.randperm(len(X_tr)).split(size):
            batch = torch.stack([jitter(img) for img in X_tr[i]])
            opt.zero_grad()
            loss_fn(net(batch), Y_tr[i]).backward()
            opt.step()
            sched.step()
        print("net", n + 1, "epoch", epoch + 1, "done", flush=True)
    val_probs.append(predict(net, X_val))
    test_probs.append(predict(net, X_test))
    torch.save(net.state_dict(), f"digit_cnn_{n + 1}.pt")
    one = val_probs[-1].argmax(1)
    print(f"RESULT net{n + 1} alone acc={(one == y_val).mean():.4%} wrong={(one != y_val).sum()} parameters={sum(w.numel() for w in net.parameters())}", flush=True)

q = np.mean(val_probs, axis=0)
g, s = q.argmax(1), q.max(1)
print(f"RESULT vote acc={(g == y_val).mean():.4%} wrong={(g != y_val).sum()} of {len(y_val)}")
for t in (0.80, 0.95):
    k = s >= t
    print(f"RESULT vote threshold={t} answered={k.mean():.2%} correct={(g[k] == y_val[k]).mean():.4%} wrong_answers={(g[k] != y_val[k]).sum()}")

# Saved only, not submitted
pred = np.mean(test_probs, axis=0).argmax(1)
pd.DataFrame({"ImageId": np.arange(1, len(pred) + 1), "Label": pred}).to_csv("submission.csv", index=False)
print("saved submission.csv")
