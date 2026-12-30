# Photo in, object named, questions answered.
# Usage:  python ask.py photo.jpg
# Needs these files in a "models" folder next to this script:
#   student.pt, objects.json          (from the Kaggle notebook teacher-student-100)
#   qa-model-2/                       (from the Kaggle notebook object-qa-model-2)
import json, re, sys
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models
from torchvision.transforms import v2
from transformers import AutoModelForCausalLM, AutoTokenizer

CUTOFF = 0.80   # below this the image model says it does not know
SOURCES = {"student.pt": None, "objects.json": None, "qa-model-2": None}


class Connected:
    def __init__(self, student, objects, qa_dir):
        self.names = [n.replace("_", " ") for n in json.loads(Path(objects).read_text())]
        self.eye = models.mobilenet_v3_small()
        self.eye.classifier[3] = nn.Linear(self.eye.classifier[3].in_features, 100)
        self.eye.load_state_dict(torch.load(student, map_location="cpu"))
        self.eye.eval()
        self.tok = AutoTokenizer.from_pretrained(qa_dir)
        self.qa = AutoModelForCausalLM.from_pretrained(qa_dir).float().eval()
        # The image model learned from 32x32 photos, so shrink to that first
        self.prepare = v2.Compose([
            v2.ToImage(), v2.Resize((160, 160), antialias=True), v2.ToDtype(torch.float32, scale=True),
            v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def see(self, photo):
        """photo is a PIL image. Returns (name or None, best guess, confidence)."""
        side = min(photo.size)
        small = ImageOps.fit(photo.convert("RGB"), (side, side)).resize((32, 32), Image.LANCZOS)
        with torch.no_grad():
            p = self.eye(self.prepare(small)[None]).softmax(1)[0]
        sure, i = p.max(0)
        guess = self.names[int(i)]
        return (guess if sure >= CUTOFF else None), guess, float(sure)

    def answer(self, question, name):
        """Puts the object's name where the question says 'it', then asks the language model."""
        thing = name if name in ("cattle", "aquarium fish") else ("an " if name[0] in "aeiou" else "a ") + name
        q = re.sub(r"\b(it|this)\b", thing, question.strip(), flags=re.I)
        text = self.tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False)
        with torch.no_grad():
            out = self.qa.generate(**enc, max_new_tokens=60, do_sample=False, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True).strip()


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python ask.py photo.jpg")
    here = Path(__file__).resolve().parent / "models"
    bot = Connected(here / "student.pt", here / "objects.json", here / "qa-model-2")
    photo = ImageOps.exif_transpose(Image.open(sys.argv[1]))
    name, guess, sure = bot.see(photo)
    if name is None:
        print(f"I don't know what this is. (Weak guess: {guess}, {sure:.0%})")
        return
    print(f"This looks like: {name} ({sure:.0%})")
    print("Ask about it, for example: What does it look like?   (empty line to stop)")
    while question := input("> ").strip():
        print(bot.answer(question, name))


if __name__ == "__main__":
    main()
