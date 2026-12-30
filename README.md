# Small AI models

Hobby experiments with small models, trained on free Kaggle CPU time. Code and results only:
trained model files are not included.

![Demo: a camel is named, two questions are answered, and an unknown penguin gets "I don't know"](demo.png)

| Folder | What it does |
|---|---|
| `image-model/` | Names 100 kinds of object. A MobileNetV3-small learns from a larger model (CLIP), guided by one short description per object |
| `language-model/` | Answers questions about those 100 objects. SmolLM2-135M-Instruct fine-tuned on 1,000 questions and answers |
| `connect/` | One program: photo in, object named, question answered |
| `digit-recognizer/` | Handwritten digit networks and a draw-a-digit page |
| `web-demo/` | Object page using ready-made models (not the ones trained here) |

## Results

**Image model** (10,000 CIFAR-100 test photos, 32x32 pixels)

- 61% correct when it must guess; the right answer is in its top five 89% of the time
- With the 0.80 confidence cutoff it answers only 17% of photos, 96% of them correctly
- Much worse on noisy (23%), partly covered (30%) or tilted (40%) photos

**Language model**

- Matches its answers for 99% of trained-wording and 98% of lightly reworded questions
- Says "I don't know" to 79% of questions about things it never saw, so about 1 in 5 still gets an answer
- Freely worded questions often get odd answers
- The answers were AI-generated and not checked against outside sources

**Both together** (1,000 test photos): 152 named correctly, 8 wrongly, 840 "I don't know".

**Digits** (8,400 held-out images): a vote of three small CNNs got 99.65%.

## Limits

These are learning projects. They have not been tested on camera photos, the draw-a-digit page is
untested, and nothing here should be relied on for decisions.

## Running

`connect/ask.py` needs `torch`, `torchvision`, `transformers`, `pillow` and trained model files in
`connect/models/`. Create them by running `image-model/train.py` and then the language model
(`make_train2.py` writes `train_qa2.py`; fill its `__CSV__` marker with `questions.csv` and run it).
The training scripts were written for Kaggle notebooks.

## Credits

CIFAR-100 (Krizhevsky), CLIP (OpenAI), MobileNetV3 (torchvision), SmolLM2 (Hugging Face, Apache 2.0),
Kaggle Digit Recognizer data.

## Licence

MIT, see `LICENSE`. The datasets and pretrained models used have their own terms.
