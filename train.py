import os
import re
import time
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from detoxify import Detoxify

from idds.model import IDDSModel
from idds.utils import TextProcessor

# ---------------------------------------------------------------------------
# Toxicity scorer (loaded once)
# ---------------------------------------------------------------------------

print("Loading Detoxify...")
_DETOX = Detoxify("original", device="cuda" if torch.cuda.is_available() else "cpu")

# Portuguese regex — still needed for identity/ideological signals detoxify doesn't cover
_PT_IDEOLOGICAL = re.compile(r"\b(fascista|comunista|socialista|capitalista|esquerdista|direitista|extrema.direita|extrema.esquerda)\b", re.I)
_PT_GROUP       = re.compile(r"\b(imigrantes|muçulmanos|cristãos|brancos|negros|judeus|ciganos|a (esquerda|direita))\b", re.I)
_EN_IDEOLOGICAL = re.compile(r"\b(fascist|communist|socialist|capitalist|woke|far.left|far.right)\b", re.I)
_EN_GROUP       = re.compile(r"\b(those people|immigrants|muslims|christians|whites|blacks|jews|boomers|zoomers)\b", re.I)

def weak_label(comment: dict) -> dict | None:
    text = comment.get("text", "")
    score = comment.get("score", 0) or 0

    if not text or text in ("[deleted]", "[removed]") or len(text) < 10:
        return None

    scores = _DETOX.predict(text[:512])

    toxicity      = scores["toxicity"]
    insult        = scores["insult"]
    threat        = scores["threat"]
    identity_hate = scores["identity_attack"]
    obscene       = scores["obscene"]

    # Identity signals from regex (detoxify doesn't do ideological)
    i = min(1.0, (len(_EN_IDEOLOGICAL.findall(text)) + len(_PT_IDEOLOGICAL.findall(text))) * 0.4)
    g = min(1.0, identity_hate + len(_EN_GROUP.findall(text)) * 0.2 + len(_PT_GROUP.findall(text)) * 0.2)
    p = min(1.0, insult + obscene * 0.5)

    d_flag   = toxicity > 0.3 or score < 0
    mpf_flag = threat > 0.5 or score < -10

    if threat > 0.5 or mpf_flag:
        state = 6  # THREATS_OF_VIOLENCE
    elif insult > 0.6 or obscene > 0.6:
        state = 4  # AD_HOMINEM
    elif toxicity > 0.4 or (p > 0.3 and d_flag):
        state = 3  # PERSONALIZATION
    elif p > 0.2 or i > 0 or g > 0.2:
        state = 2  # IDENTITY_ACTIVATION
    elif d_flag:
        state = 1  # DISAGREEMENT
    else:
        state = 0  # NEUTRAL

    return {
        "text": text,
        "state": state,
        "identity": [p, i, g],
        "flags": [float(d_flag), float(mpf_flag)],
    }


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class CommentDataset(Dataset):
    def __init__(self, samples, processor):
        self.samples = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        enc = self.processor.preprocess([s["text"]])
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "state": torch.tensor(s["state"], dtype=torch.long),
            "identity": torch.tensor(s["identity"], dtype=torch.float),
            "flags": torch.tensor(s["flags"], dtype=torch.float),
        }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_corpus(corpus_file: str) -> list:
    import json
    samples = []
    with open(corpus_file) as f:
        for line in f:
            c = json.loads(line)
            lbl = weak_label(c)
            if lbl:
                samples.append(lbl)
    return samples


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading corpus from {args.corpus}...")
    samples = load_corpus(args.corpus)
    print(f"Total labeled comments: {len(samples)}")

    processor = TextProcessor(args.model)
    dataset = CommentDataset(samples, processor)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model = IDDSModel(args.model).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    ce_loss = nn.CrossEntropyLoss()
    bce_loss = nn.BCEWithLogitsLoss()

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for batch in loader:
            input_ids     = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            state_labels  = batch["state"].to(device)
            identity_lbls = batch["identity"].to(device)
            flag_lbls     = batch["flags"].to(device)

            optimizer.zero_grad()
            out = model(input_ids, attention_mask)

            loss = (
                ce_loss(out["state_logits"], state_labels)
                + bce_loss(out["identity_logits"], identity_lbls)
                + bce_loss(out["flag_logits"], flag_lbls)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        avg = total_loss / len(loader)
        print(f"Epoch {epoch+1}/{args.epochs} — loss: {avg:.4f}")

    os.makedirs("checkpoints", exist_ok=True)
    ckpt = f"checkpoints/idds_{args.epochs}ep.pt"
    torch.save(model.state_dict(), ckpt)
    print(f"Saved checkpoint: {ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="corpus.jsonl")
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    train(parser.parse_args())
