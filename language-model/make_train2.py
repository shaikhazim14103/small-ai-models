# Writes train_qa2.py: train_qa.py plus "I don't know" examples for things that were never taught.
import csv

things = """giraffe penguin panda horse laptop zebra gorilla monkey koala sloth deer moose goat sheep pig donkey llama
hippopotamus rhinoceros cheetah jaguar panther hyena jackal coyote badger weasel ferret mole bat hedgehog armadillo
walrus manatee octopus squid jellyfish starfish seahorse salmon tuna eel frog toad salamander newt iguana chameleon gecko
alligator tortoise eagle hawk falcon owl parrot pigeon sparrow crow swan duck goose chicken turkey peacock flamingo
ostrich pelican woodpecker hummingbird ant wasp fly mosquito moth dragonfly grasshopper cricket ladybird scorpion centipede
banana mango grape strawberry watermelon pineapple peach cherry plum lemon lime coconut papaya kiwi avocado tomato potato
carrot onion garlic cucumber pumpkin cabbage lettuce spinach broccoli corn wheat rice bean pea cactus fern bamboo moss
daisy lily lotus lavender cedar birch computer monitor printer camera radio speaker headphones microphone tablet watch
calculator remote battery charger fan heater refrigerator oven stove toaster blender kettle microwave dishwasher vacuum
iron sofa desk shelf drawer mirror window door curtain carpet pillow blanket towel soap toothbrush comb scissors knife
fork spoon pan pot jar box basket bag backpack suitcase umbrella hat shoe boot sock shirt trousers jacket dress glove
belt ring necklace glasses key lock hammer screwdriver wrench saw drill nail screw ladder rope bucket shovel rake broom
pen pencil eraser ruler book notebook envelope stamp coin candle balloon kite drum guitar piano violin flute trumpet
football basketball tennis racket skateboard scooter helicopter airplane boat ship submarine ambulance taxi van lorry
windmill lighthouse pyramid tent igloo tunnel dam fountain statue church temple stadium airport volcano river lake island
desert glacier waterfall cave beach valley rainbow moon sun planet comet""".split()

first_tests = ["giraffe", "penguin", "panda", "horse", "laptop"]
import random
random.seed(7)
rest = [t for t in things if t not in first_tests]
held = first_tests + random.sample(rest, 55)      # never trained on, used only for testing
train = [t for t in things if t not in held]
known = {r["object"] for r in csv.DictReader(open("questions.csv", encoding="utf-8-sig"))}
assert not known & set(things), known & set(things)
assert len(things) == len(set(things))

s = open("train_qa.py", encoding="utf-8").read()
extra = f'''
TRAIN_UNKNOWN = {train!r}
HELD_UNKNOWN = {held!r}
TEMPLATES = ["What is {{a}}?", "What does {{a}} look like?", "How big is {{a}}?", "Where does {{a}} live?",
             "Where would you find {{a}}?", "What is {{a}} used for?", "What does {{a}} eat?", "What is {{a}} made of?",
             "Where does {{a}} grow?", "What is special about {{a}}?", "How does {{a}} work?", "How can you tell {{a}} apart from something similar?"]
def art(n):
    return ("an " if n[0] in "aeiou" else "a ") + n
'''
s = s.replace('def prompt(q):', extra + '\ndef prompt(q):')

# test function: add refusal measures
s = s.replace('''    for q in show + untaught:''', '''    unknown = [random.Random(i).choice(TEMPLATES).format(a=art(n)) for i, n in enumerate(HELD_UNKNOWN * 3)]
    got = [ask(q) for q in unknown]
    print(f"RESULT {label} unseen_things: said_dont_know={sum(g == IDK for g in got) / len(got):.1%} of {len(got)}", flush=True)
    for set_name, qs in (("known_trained", [r["question"] for r in known]), ("known_reworded", [q for q, _, _ in reworded]),
                         ("known_freely_worded", [f"Tell me about the {n}." for n in sorted({r["object"] for r in rows})])):
        got = [ask(q) for q in qs]
        print(f"RESULT {label} {set_name}: wrongly_said_dont_know={sum(g == IDK for g in got) / len(got):.1%} of {len(got)}", flush=True)
        if set_name == "known_freely_worded":
            for q, g in list(zip(qs, got))[:8]:
                print(f"RESULT {label} free Q: {q} A: {g!r}")
    for q in show + untaught:''')
s = s.replace('test("before")\n', 'IDK = "I don\'t know."\n')
s = s.replace('''epochs, size = 10, 8''', '''for i, n in enumerate(TRAIN_UNKNOWN):
    for t in random.sample(TEMPLATES, 4):
        head = tok(prompt(t.format(a=art(n))), add_special_tokens=False).input_ids
        tail = tok(IDK, add_special_tokens=False).input_ids + [tok.eos_token_id]
        data.append((head + tail, [-100] * len(head) + tail))
print(f"RESULT examples={len(data)} unknown_things_trained={len(TRAIN_UNKNOWN)} held_out={len(HELD_UNKNOWN)}", flush=True)

epochs, size = 8, 8''')
s = s.replace('"qa-model"', '"qa-model-2"').replace('saved qa-model', 'saved qa-model-2')
open("train_qa2.py", "w", encoding="utf-8").write(s)
print(len(things), "things:", len(train), "for training,", len(held), "held out")
