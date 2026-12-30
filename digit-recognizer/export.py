import glob, json, base64
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.model_selection import train_test_split

def find(name):
    return glob.glob(f"/kaggle/input/**/{name}", recursive=True)[0]

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

net = nn.Sequential(block(1, 32), block(32, 64), block(64, 96), nn.Flatten(), nn.Dropout(0.4), nn.Linear(96 * 3 * 3, 10))
net.load_state_dict(torch.load(find("digit_cnn_1.pt"), map_location="cpu"))
net.eval()

train = pd.read_csv(find("train.csv"))
x = train.drop(columns="label").values
y = train["label"].values
_, x_val, _, y_val = train_test_split(x, y, test_size=0.2, random_state=1)
X = torch.tensor(x_val / 255, dtype=torch.float32).reshape(-1, 1, 28, 28)
with torch.no_grad():
    p = torch.cat([net(b).softmax(1) for b in X.split(512)]).numpy()
guess = p.argmax(1)

b64 = lambda a: base64.b64encode(a.tobytes()).decode()
def item(i):
    return {"px": b64(x_val[i].astype(np.uint8)), "true": int(y_val[i]), "guess": int(guess[i]), "probs": [round(float(v), 6) for v in p[i]]}

weights = {k: {"shape": list(v.shape), "data": b64(v.numpy().astype("<f4"))}
           for k, v in net.state_dict().items() if not k.endswith("num_batches_tracked")}
wrong = sorted(np.flatnonzero(guess != y_val), key=lambda i: -p[i].max())
data = {"total": len(y_val), "accuracy": float((guess == y_val).mean()), "weights": weights,
        "mistakes": [item(i) for i in wrong], "checks": [item(i) for i in range(20)]}
with open("data.js", "w") as f:
    f.write("window.DIGIT_DATA=" + json.dumps(data) + ";")
print("RESULT accuracy", data["accuracy"], "mistakes", len(wrong))
