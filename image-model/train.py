# Knowledge distillation: a large model (CLIP), guided by written descriptions, teaches a small one.
# The small model never sees the true labels of its training photos.
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models
from torchvision.transforms import v2
from transformers import CLIPModel, CLIPProcessor

torch.manual_seed(1)
dev = "cuda" if torch.cuda.is_available() else "cpu"
a = datasets.CIFAR100("/kaggle/temp", train=True, download=True)
b = datasets.CIFAR100("/kaggle/temp", train=False, download=True)

test_i = np.arange(len(b))          # all 10,000 test photos
train_i = np.arange(len(a))         # all 50,000 training photos, labels unused
t = np.array(a.targets)

# One short description per class, matched by name
desc = {'apple': 'a round red or green fruit with a short stem', 'aquarium_fish': 'a small colourful fish swimming in a tank', 'baby': 'a very young human infant with a round face', 'bear': 'a large furry animal with a heavy body and round ears', 'beaver': 'a brown rodent with a flat paddle tail that lives by water', 'bed': 'a piece of furniture for sleeping, with a mattress and pillows', 'bee': 'a small striped yellow and black insect with wings', 'beetle': 'an insect with a hard shiny shell', 'bicycle': 'a two-wheeled vehicle with pedals and handlebars', 'bottle': 'a container with a narrow neck for liquids', 'bowl': 'a round deep dish for food', 'boy': 'a young male child', 'bridge': 'a structure carrying a road over water or a valley', 'bus': 'a long road vehicle with many windows for passengers', 'butterfly': 'an insect with large patterned wings', 'camel': 'a desert animal with a hump and long legs', 'can': 'a small metal cylinder for food or drink', 'castle': 'a large old stone building with towers', 'caterpillar': 'a soft long crawling larva with many legs', 'cattle': 'cows or bulls, large farm animals', 'chair': 'a seat with a back and legs for one person', 'chimpanzee': 'a dark-haired ape with a bare face', 'clock': 'a device with hands or numbers showing the time', 'cloud': 'white or grey clouds in the sky', 'cockroach': 'a flat brown insect with long antennae', 'couch': 'a long padded seat or sofa', 'crab': 'a sea animal with a hard shell and two claws', 'crocodile': 'a large reptile with a long snout and many teeth', 'cup': 'a small drinking vessel, often with a handle', 'dinosaur': 'a prehistoric reptile, often shown as a model or skeleton', 'dolphin': 'a grey sea mammal with a curved fin', 'elephant': 'a huge grey animal with a trunk and large ears', 'flatfish': 'a flat fish lying on the sea floor with both eyes on one side', 'forest': 'many trees growing close together', 'fox': 'a small reddish wild canine with a bushy tail', 'girl': 'a young female child', 'hamster': 'a tiny furry pet rodent with full cheeks', 'house': 'a building where people live, with a roof and windows', 'kangaroo': 'an animal that hops on strong hind legs and has a pouch', 'keyboard': 'a computer keyboard with rows of keys', 'lamp': 'a light with a shade on a stand', 'lawn_mower': 'a machine for cutting grass', 'leopard': 'a wild cat with a spotted coat', 'lion': 'a large tawny wild cat, the male with a mane', 'lizard': 'a small scaly reptile with four legs and a long tail', 'lobster': 'a sea animal with large claws and a long segmented body', 'man': 'an adult male person', 'maple_tree': 'a tree with broad pointed leaves, often red or orange', 'motorcycle': 'a two-wheeled vehicle with an engine', 'mountain': 'a tall rocky or snowy peak', 'mouse': 'a small rodent with round ears and a long thin tail', 'mushroom': 'a fungus with a stem and a cap', 'oak_tree': 'a broad tree with a thick trunk and spreading branches', 'orange': 'a round orange citrus fruit', 'orchid': 'an exotic flower with shaped petals', 'otter': 'a sleek brown swimming mammal with whiskers', 'palm_tree': 'a tall bare trunk topped with long fronds', 'pear': 'a green or yellow fruit, narrow at the top and wide below', 'pickup_truck': 'a small truck with an open cargo bed', 'pine_tree': 'an evergreen cone-shaped tree with needles', 'plain': 'wide flat open land', 'plate': 'a flat round dish for serving food', 'poppy': 'a flower with thin red petals and a dark centre', 'porcupine': 'an animal covered in long sharp quills', 'possum': 'a small grey animal with a pointed face and long tail', 'rabbit': 'a small furry animal with long ears', 'raccoon': 'an animal with a black mask on its face and a ringed tail', 'ray': 'a flat fish with wide wing-like fins and a thin tail', 'road': 'a paved way for vehicles', 'rocket': 'a tall vehicle launching into space', 'rose': 'a flower with layered petals on a thorny stem', 'sea': 'the open ocean with waves', 'seal': 'a smooth sea mammal with flippers', 'shark': 'a large predatory fish with a pointed fin', 'shrew': 'a tiny mouse-like animal with a long pointed nose', 'skunk': 'a black animal with white stripes and a bushy tail', 'skyscraper': 'a very tall city building', 'snail': 'a slow creature carrying a spiral shell', 'snake': 'a long legless reptile', 'spider': 'a creature with eight legs', 'squirrel': 'a small animal with a large bushy tail that climbs trees', 'streetcar': 'a tram running on rails in a city street', 'sunflower': 'a tall flower with yellow petals and a large dark centre', 'sweet_pepper': 'a hollow glossy vegetable, red, green or yellow', 'table': 'furniture with a flat top on legs', 'tank': 'an armoured military vehicle with tracks and a gun', 'telephone': 'a phone used to make calls', 'television': 'a screen for watching programmes', 'tiger': 'a large orange wild cat with black stripes', 'tractor': 'a farm vehicle with large rear wheels', 'train': 'railway carriages pulled along a track', 'trout': 'a speckled freshwater fish, often held by an angler', 'tulip': 'a cup-shaped spring flower on a straight stem', 'turtle': 'a reptile with a domed shell', 'wardrobe': 'a tall cupboard for clothes', 'whale': 'an enormous sea mammal', 'willow_tree': 'a tree with long drooping branches', 'wolf': 'a large wild grey canine', 'woman': 'an adult female person', 'worm': 'a soft legless creature that lives in soil'}
assert sorted(desc) == sorted(a.classes)
words = [["a " + c.replace("_", " "), desc[c]] for c in a.classes]

name = "openai/clip-vit-base-patch32"
teacher = CLIPModel.from_pretrained(name).to(dev).eval()
proc = CLIPProcessor.from_pretrained(name)

def teach(ds, idx):
    with torch.no_grad():
        text = []
        for d in words:
            tok = proc(text=["a photo of " + w for w in d], return_tensors="pt", padding=True).to(dev)
            e = teacher.text_projection(teacher.text_model(**tok).pooler_output)
            e = (e / e.norm(dim=-1, keepdim=True)).mean(0)
            text.append(e / e.norm())
        text = torch.stack(text)
        out = []
        for s in range(0, len(idx), 128):
            px = proc(images=[ds.data[i] for i in idx[s:s + 128]], return_tensors="pt").pixel_values.to(dev)
            v = teacher.visual_projection(teacher.vision_model(pixel_values=px).pooler_output)
            v = v / v.norm(dim=-1, keepdim=True)
            out.append((100 * v @ text.T).softmax(1).cpu())
    return torch.cat(out)

soft = teach(a, train_i)
teacher_test = teach(b, test_i)
y_test = torch.tensor(np.array(b.targets)[test_i])
print(f"RESULT teacher accuracy={(teacher_test.argmax(1) == y_test).float().mean().item():.2%}", flush=True)
print(f"RESULT teacher labels on training photos correct={(soft.argmax(1).numpy() == t[train_i]).mean():.2%}", flush=True)

norm = [v2.ToDtype(torch.float32, scale=True), v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
base = [v2.ToImage(), v2.Resize((160, 160), antialias=True)]
plain = v2.Compose(base + norm)
varied = v2.Compose(base + [v2.RandomHorizontalFlip(), v2.RandomAffine(10, (0.1, 0.1), (0.85, 1.15)), v2.ColorJitter(0.2, 0.2, 0.2)] + norm)

class Photos(Dataset):
    def __init__(self, ds, idx, tf, target):
        self.ds, self.idx, self.tf, self.target = ds, idx, tf, target
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, k):
        return self.tf(self.ds.data[self.idx[k]]), self.target[k]

tl = DataLoader(Photos(a, train_i, varied, soft), batch_size=64, shuffle=True, num_workers=4, drop_last=True)
el = DataLoader(Photos(b, test_i, plain, y_test), batch_size=128, num_workers=4)

net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
net.classifier[3] = nn.Linear(net.classifier[3].in_features, 100)
net.to(dev)
epochs = 12
opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=6e-4, epochs=epochs, steps_per_epoch=len(tl))
for e in range(epochs):
    net.train()
    for x, q in tl:
        opt.zero_grad()
        nn.functional.cross_entropy(net(x.to(dev)), q.to(dev)).backward()
        opt.step(); sched.step()
    print("epoch", e + 1, "done", flush=True)

net.eval()
with torch.no_grad():
    p = torch.cat([net(x.to(dev)).softmax(1).cpu() for x, _ in el])
sure, g = p.max(1)
k = sure >= 0.80
print(f"RESULT student accuracy={(g == y_test).float().mean().item():.2%} answered={k.float().mean().item():.2%} correct_when_answered={(g[k] == y_test[k]).float().mean().item():.2%}")
import json
top5 = (p.topk(5).indices == y_test[:, None]).any(1).float().mean().item()
print(f"RESULT student top5={top5:.2%} parameters={sum(w.numel() for w in net.parameters())}")
json.dump(a.classes, open("objects.json", "w"))
torch.save(net.state_dict(), "student.pt")
print("saved student.pt")
