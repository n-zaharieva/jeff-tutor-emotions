"""
Try the fine-tuned tutor model yourself.

Type a student message and see which of the six labels Jeff picks, with the
probability of every label, for the fine-tuned model (with tutor_adapter/) and
for the base model before fine-tuning. Uses the same prompt and answer
read-out as train_tutor_adapter.py.

Run from this repository's folder:
    uv run --project ../jeff --with peft --with transformers --with accelerate python try_jeff.py

Type a message and press Enter. Type q to quit.
"""

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

from train_tutor_adapter import (BASE_MODEL, BASE_REVISION, DEVICE, LABEL_NAMES, letter_token_ids,
                                 option_logits)

ADAPTER_DIR = "tutor_adapter"
ACTIONS = {
    "frustrated": "encourage",
    "confused": "explain again",
    "bored": "make it more engaging",
    "confident": "give a harder task",
    "neutral": "continue normally",
    "distressed": "hand over to a counsellor",
}


def probabilities(model, tok, message, letter_ids):
    with torch.no_grad():
        return F.softmax(option_logits(model, tok, message, letter_ids), dim=-1).cpu().tolist()


def show(title, probs):
    best = max(range(len(probs)), key=lambda i: probs[i])
    print(f"\n  {title}: {LABEL_NAMES[best].upper()} ({probs[best]:.2f}) -> tutor: {ACTIONS[LABEL_NAMES[best]]}")
    for i in sorted(range(len(probs)), key=lambda i: -probs[i]):
        bar = "#" * round(probs[i] * 30)
        print(f"    {LABEL_NAMES[i]:<11} {probs[i]:.2f} {bar}")


def main():
    print("Loading Jeff's base model and your adapter (this takes a moment) ...")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    base = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=torch.float32)
    model = PeftModel.from_pretrained(base, ADAPTER_DIR).to(DEVICE)
    model.eval()
    letter_ids = letter_token_ids(tok)
    print("Ready. Type a student message (q to quit).")

    while True:
        message = input("\nStudent: ").strip()
        if message.lower() in {"q", "quit", "exit"}:
            break
        if not message:
            continue
        show("Fine-tuned", probabilities(model, tok, message, letter_ids))
        with model.disable_adapter():
            show("Before fine-tuning", probabilities(model, tok, message, letter_ids))


if __name__ == "__main__":
    main()
