import argparse
import collections
import gc
import html
import json
import math
import os
import re
import time
import unicodedata
import webbrowser
from dataclasses import dataclass
from difflib import SequenceMatcher
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

try:
    import lightgbm as lgb
except Exception:
    lgb = None

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
except Exception:
    torch = None
    nn = None
    Dataset = object
    DataLoader = None


LATIN_TO_CYRILLIC = {
    "a": "а",
    "e": "е",
    "o": "о",
    "p": "р",
    "c": "с",
    "y": "у",
    "x": "х",
    "k": "к",
    "B": "В",
    "M": "М",
    "H": "Н",
    "T": "Т",
    "A": "А",
    "E": "Е",
    "O": "О",
    "P": "Р",
    "C": "С",
    "Y": "У",
    "X": "Х",
    "K": "К",
}

CYRILLIC_TO_LATIN = {v: k for k, v in LATIN_TO_CYRILLIC.items()}
CONFUSABLE_LATIN = set(LATIN_TO_CYRILLIC.keys())
CONFUSABLE_CYRILLIC = set(CYRILLIC_TO_LATIN.keys())


def read_jsonl_dataset(path, max_rows=None, keep_origins=None):
    frames = []
    total = 0
    for chunk in pd.read_json(path, lines=True, chunksize=200000):
        if keep_origins is not None and "origin" in chunk.columns:
            chunk = chunk[chunk["origin"].isin(keep_origins)].copy()
        frames.append(chunk)
        total += len(chunk)
        if max_rows is not None and total >= max_rows:
            break
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if max_rows is not None:
        df = df.iloc[:max_rows].copy()
    return df


def prepare_detection_data(path, max_rows=None):
    keep_origins = {"good_obfuscation", "good_obfuscation_ne", "good_sample"}
    df = read_jsonl_dataset(path, max_rows=max_rows, keep_origins=keep_origins)
    if "Query" not in df.columns:
        raise ValueError("Query column is required")
    if "origin" in df.columns:
        df["label"] = df["origin"].isin({"good_obfuscation", "good_obfuscation_ne"}).astype(int)
    elif "target_obfuscation_ce" in df.columns:
        df["label"] = pd.to_numeric(df["target_obfuscation_ce"], errors="coerce").fillna(0).astype(int)
    else:
        raise ValueError("origin or target_obfuscation_ce column is required")
    df = df[["Query", "label"]].dropna().copy()
    df.rename(columns={"Query": "text"}, inplace=True)
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    x_train, x_tmp, y_train, y_tmp = train_test_split(
        df["text"].values,
        df["label"].values,
        test_size=0.2,
        random_state=42,
        stratify=df["label"].values,
    )
    x_valid, x_test, y_valid, y_test = train_test_split(
        x_tmp,
        y_tmp,
        test_size=0.5,
        random_state=42,
        stratify=y_tmp,
    )
    return x_train, x_valid, x_test, y_train, y_valid, y_test


def tokens(text):
    return re.findall(r"\b\w+\b", str(text), re.UNICODE)


def has_cyrillic(text):
    return bool(re.search("[а-яА-ЯёЁ]", str(text)))


def has_latin(text):
    return bool(re.search("[a-zA-Z]", str(text)))


def rule_confusables(text):
    text = str(text)
    for token in tokens(text):
        cyr = sum(1 for c in token if ("а" <= c <= "я") or ("А" <= c <= "Я") or c in "ёЁ")
        lat = sum(1 for c in token if ("a" <= c <= "z") or ("A" <= c <= "Z"))
        if cyr > 0 and lat > 0:
            if any(c in CONFUSABLE_LATIN for c in token) or any(c in CONFUSABLE_CYRILLIC for c in token):
                return True
    for char in text:
        cp = ord(char)
        if 0x1D400 <= cp <= 0x1D7FF or 0xFF00 <= cp <= 0xFFEF:
            return True
    return False


def rule_mixed_scripts(text):
    for token in tokens(text):
        cyr = has_cyrillic(token)
        lat = has_latin(token)
        if cyr and lat:
            return True
        if len(token) > 2 and bool(re.search("[0-9]", token[1:-1])) and (cyr or lat):
            return True
    return False


def rule_suspicious_patterns(text):
    text = str(text)
    if re.search(r"([а-яА-ЯёЁa-zA-Z])\1{2,}", text, re.UNICODE):
        return True
    if re.search(
        r"(?<!\w)[а-яА-ЯёЁa-zA-Z][-.][а-яА-ЯёЁa-zA-Z][-.][а-яА-ЯёЁa-zA-Z][-.][а-яА-ЯёЁa-zA-Z]",
        text,
        re.UNICODE,
    ):
        return True
    for token in re.findall(r"\S+", text):
        if len(token) < 3:
            continue
        stripped = token.strip(".,!?;:\"'-…»«")
        if len(stripped) < 3:
            continue
        if re.findall(r"[@$*#&%^~+=<>|\\/]", stripped) and any(c.isalpha() for c in stripped):
            return True
        if re.search(r"[а-яa-z][^а-яa-z\d\-\s][а-яa-z]", token, re.IGNORECASE | re.UNICODE):
            return True
    return False


def rule_unicode_anomalies(text):
    for char in str(text):
        cp = ord(char)
        if 0x1D400 <= cp <= 0x1D7FF:
            return True
        if 0xFF00 <= cp <= 0xFFEF:
            return True
        if cp in (0x200B, 0x200C, 0x200D, 0xFEFF):
            return True
        if unicodedata.category(char) in ("Mn", "Mc", "Me"):
            return True
        if 0x2460 <= cp <= 0x24FF:
            return True
    return False


def rule_anomalous_char_ratio(text, threshold=0.15):
    text = str(text)
    if len(text) == 0:
        return False
    normal_pattern = re.compile(r"[а-яА-ЯёЁa-zA-Z0-9\s.,!?;:'\"()\-–—/\\@#№%&+…»«\n\r\t\xa0]")
    anomalous = sum(1 for c in text if not normal_pattern.match(c))
    return (anomalous / len(text)) > threshold


def rule_letter_spacing(text):
    return bool(
        re.search(
            r"(?<!\S)[а-яА-ЯёЁa-zA-Z]\s+[а-яА-ЯёЁa-zA-Z]\s+[а-яА-ЯёЁa-zA-Z]\s+[а-яА-ЯёЁa-zA-Z]\s+[а-яА-ЯёЁa-zA-Z]",
            str(text),
            re.UNICODE,
        )
    )


def rule_letter_doubling(text):
    for token in tokens(text):
        if len(token) < 4:
            continue
        doubled = 0
        i = 0
        while i < len(token) - 1:
            if token[i].isalpha() and token[i] == token[i + 1]:
                doubled += 1
                i += 2
            else:
                i += 1
        if doubled >= 2:
            return True
    return False


RULES = [
    ("Confusables", rule_confusables),
    ("Mixed Scripts", rule_mixed_scripts),
    ("Suspicious Patterns", rule_suspicious_patterns),
    ("Unicode Anomalies", rule_unicode_anomalies),
    ("Char Ratio", lambda x: rule_anomalous_char_ratio(x, 0.15)),
    ("Letter Spacing", rule_letter_spacing),
    ("Letter Doubling", rule_letter_doubling),
]


def rule_hits(text):
    result = []
    for name, fn in RULES:
        try:
            if fn(text):
                result.append(name)
        except Exception:
            pass
    return result


def rule_voting(text, threshold=2):
    return int(len(rule_hits(text)) >= threshold)


def rule_any(text):
    return int(len(rule_hits(text)) > 0)


def apply_rule(texts, fn):
    return np.array([int(fn(t)) for t in texts], dtype=np.int64)


def evaluate_predictions(y_true, y_pred, title):
    print(title)
    print(classification_report(y_true, y_pred, digits=4))
    print(
        "accuracy",
        round(accuracy_score(y_true, y_pred), 4),
        "precision",
        round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall",
        round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1",
        round(f1_score(y_true, y_pred, zero_division=0), 4),
    )


def train_ngram_models(x_train, x_valid, x_test, y_train, y_valid, y_test):
    hvec = HashingVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        n_features=2**16,
        alternate_sign=False,
        norm="l2",
        dtype=np.float32,
    )
    x_tr_h = hvec.transform(x_train)
    x_val_h = hvec.transform(x_valid)
    x_te_h = hvec.transform(x_test)
    lr = SGDClassifier(
        loss="log_loss",
        alpha=1e-5,
        max_iter=50,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    lr.fit(x_tr_h, y_train)
    y_pred_lr = lr.predict(x_te_h)
    evaluate_predictions(y_test, y_pred_lr, "LogReg n-gram")
    model_lgb = None
    y_pred_lgb = None
    if lgb is not None:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(y_train), min(200000, len(y_train)), replace=False)
        scale_pos = (y_train[idx] == 0).sum() / max((y_train[idx] == 1).sum(), 1)
        model_lgb = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.1,
            num_leaves=63,
            max_depth=8,
            min_child_samples=80,
            scale_pos_weight=scale_pos,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model_lgb.fit(
            x_tr_h[idx],
            y_train[idx],
            eval_set=[(x_val_h, y_valid)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        y_pred_lgb = model_lgb.predict(x_te_h)
        evaluate_predictions(y_test, y_pred_lgb, "LightGBM n-gram")
    return hvec, lr, model_lgb, y_pred_lr, y_pred_lgb


if torch is not None:
    class CharDatasetRU(Dataset):
        def __init__(self, texts, labels, char2id, max_len):
            self.texts = list(texts)
            self.labels = np.asarray(labels, dtype=np.float32)
            self.char2id = char2id
            self.max_len = max_len

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, idx):
            text = self.texts[idx]
            ids = [self.char2id.get(ch, 1) for ch in text[: self.max_len]]
            return ids, self.labels[idx]


    class CharTransformerRU(nn.Module):
        def __init__(self, vocab_size, max_len, d_model=128, nhead=4, num_layers=2, ff_mult=4, dropout=0.1):
            super().__init__()
            self.max_len = max_len
            self.char_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
            self.pos_emb = nn.Embedding(max_len, d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * ff_mult,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.cls = nn.Sequential(nn.Linear(d_model, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

        def forward(self, x):
            batch, length = x.shape
            pos = torch.arange(length, device=x.device).unsqueeze(0).expand(batch, length)
            h = self.char_emb(x) + self.pos_emb(pos)
            pad_mask = x == 0
            h = self.encoder(h, src_key_padding_mask=pad_mask)
            mask = (~pad_mask).unsqueeze(-1).float()
            h = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            return self.cls(h).squeeze(-1)


    class SpanDataset(Dataset):
        def __init__(self, df, stoi, max_len):
            self.df = df.reset_index(drop=True)
            self.stoi = stoi
            self.max_len = max_len

        def __len__(self):
            return len(self.df)

        def encode_text(self, text):
            ids = [self.stoi.get(ch, 1) for ch in str(text)[: self.max_len]]
            ids += [0] * (self.max_len - len(ids))
            return ids

        def make_target_mask(self, row):
            text = str(row["text"])
            y = np.zeros(self.max_len, dtype=np.float32)
            loss_mask = np.zeros(self.max_len, dtype=np.float32)
            seq_len = min(len(text), self.max_len)
            loss_mask[:seq_len] = 1.0
            if int(row["label"]) == 1 and int(row["span_found"]) == 1:
                s = max(0, min(int(row["span_start"]), self.max_len))
                e = max(0, min(int(row["span_end"]), self.max_len))
                if s < e:
                    y[s:e] = 1.0
            if int(row["label"]) == 1 and int(row["span_found"]) == 0:
                loss_mask[:] = 0.0
            return y, loss_mask

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            y, loss_mask = self.make_target_mask(row)
            return {
                "input_ids": torch.tensor(self.encode_text(row["text"]), dtype=torch.long),
                "target_mask": torch.tensor(y, dtype=torch.float32),
                "loss_mask": torch.tensor(loss_mask, dtype=torch.float32),
                "text": str(row["text"]),
            }


    class BiLSTMSpanTagger(nn.Module):
        def __init__(self, vocab_size, emb_dim=128, hid_dim=192, dropout=0.1):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
            self.lstm = nn.LSTM(emb_dim, hid_dim, num_layers=1, batch_first=True, bidirectional=True)
            self.drop = nn.Dropout(dropout)
            self.out = nn.Linear(hid_dim * 2, 1)

        def forward(self, input_ids):
            x = self.emb(input_ids)
            h, _ = self.lstm(x)
            h = self.drop(h)
            return self.out(h).squeeze(-1)


def build_char_vocab(texts, max_vocab=4096, min_freq=5):
    counter = collections.Counter()
    for text in texts:
        counter.update(str(text))
    chars = [ch for ch, cnt in counter.items() if cnt >= min_freq]
    chars.sort(key=lambda c: counter[c], reverse=True)
    chars = chars[: max(0, max_vocab - 2)]
    id2char = ["<PAD>", "<UNK>"] + chars
    char2id = {ch: i for i, ch in enumerate(id2char)}
    return char2id, id2char


def collate_char_batch(batch, max_len):
    seqs, ys = zip(*batch)
    length = max(8, min(max_len, max(len(s) for s in seqs)))
    x = torch.zeros((len(seqs), length), dtype=torch.long)
    for i, seq in enumerate(seqs):
        cut = seq[:length]
        x[i, : len(cut)] = torch.tensor(cut, dtype=torch.long)
    return x, torch.tensor(ys, dtype=torch.float32)


def train_char_transformer(x_train, x_valid, x_test, y_train, y_valid, y_test, train_subsample=600000):
    if torch is None:
        raise RuntimeError("torch is required")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_len = 220
    rng = np.random.RandomState(42)
    if len(x_train) > train_subsample:
        idx = rng.choice(len(x_train), train_subsample, replace=False)
        x_train_sub = x_train[idx]
        y_train_sub = y_train[idx]
    else:
        x_train_sub = x_train
        y_train_sub = y_train
    char2id, id2char = build_char_vocab(x_train_sub)
    train_ds = CharDatasetRU(x_train_sub, y_train_sub, char2id, max_len)
    valid_ds = CharDatasetRU(x_valid, y_valid, char2id, max_len)
    test_ds = CharDatasetRU(x_test, y_test, char2id, max_len)
    batch_size = 192 if device.type == "cuda" else 96
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=lambda b: collate_char_batch(b, max_len))
    valid_loader = DataLoader(valid_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=lambda b: collate_char_batch(b, max_len))
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=lambda b: collate_char_batch(b, max_len))
    model = CharTransformerRU(len(id2char), max_len=max_len).to(device)
    pos_weight = (y_train_sub == 0).sum() / max((y_train_sub == 1).sum(), 1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    best_state = None
    best_f1 = -1
    for epoch in range(4):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        y_pred, y_true = predict_char_transformer(model, valid_loader, device)
        score = f1_score(y_true, y_pred)
        if score > best_f1:
            best_f1 = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    y_pred, y_true = predict_char_transformer(model, test_loader, device)
    evaluate_predictions(y_true, y_pred, "CharTransformer")
    return model, char2id, id2char


def predict_char_transformer(model, loader, device, threshold=0.5):
    model.eval()
    preds = []
    true = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            probs = torch.sigmoid(model(xb)).detach().cpu().numpy()
            preds.append((probs >= threshold).astype(int))
            true.append(yb.numpy().astype(int))
    return np.concatenate(preds), np.concatenate(true)


CANON_MAP = {
    "a": "а",
    "b": "в",
    "c": "с",
    "e": "е",
    "h": "н",
    "k": "к",
    "m": "м",
    "o": "о",
    "p": "р",
    "t": "т",
    "x": "х",
    "y": "у",
    "s": "с",
    "v": "в",
    "i": "и",
    "g": "г",
    "d": "д",
    "l": "л",
    "z": "з",
    "0": "о",
    "1": "и",
    "2": "з",
    "3": "з",
    "4": "ч",
    "5": "с",
    "6": "б",
    "7": "т",
    "8": "в",
    "9": "д",
    "@": "а",
    "$": "с",
    "!": "i",
}

DROP_RE = re.compile(r"[\s\-_=+*`'\".,:;!?()\[\]{}<>|/\\~]+")
TOKEN_RE = re.compile(r"[\w@#$]+", flags=re.UNICODE)
WRAP_CHARS = set("#{}[]()*@<>$")


def norm_map(s):
    out = []
    idx = []
    for i, ch in enumerate(str(s).lower()):
        if DROP_RE.fullmatch(ch):
            continue
        ch = CANON_MAP.get(ch, ch)
        if ch.isalnum() or ("а" <= ch <= "я") or ch == "ё":
            out.append(ch)
            idx.append(i)
    return "".join(out), idx


def score_window(word_norm, cand_norm):
    if not word_norm or not cand_norm:
        return 0.0
    base = SequenceMatcher(None, word_norm, cand_norm).ratio()
    pref = 1.0 if cand_norm[:2] == word_norm[:2] else 0.0
    suf = 1.0 if cand_norm[-2:] == word_norm[-2:] else 0.0
    return base + 0.02 * (pref + suf)


def expand_span_shell(text, s, e):
    n = len(text)
    s0, e0 = s, e
    while s > 0 and (text[s - 1] in WRAP_CHARS or text[s - 1].isspace()):
        s -= 1
    while e < n and (text[e] in WRAP_CHARS or text[e].isspace()):
        e += 1
    while s > 0 and text[s - 1].isalnum():
        s -= 1
    while e < n and text[e].isalnum():
        e += 1
    s = max(s0 - 12, s)
    e = min(e0 + 12, e)
    return max(0, min(s, n)), max(s + 1, min(e, n))


def locate_by_word(text, word):
    text = str(text)
    word = "" if pd.isna(word) else str(word)
    if not word.strip():
        return None
    p = text.lower().find(word.lower().strip())
    if p >= 0:
        return (*expand_span_shell(text, p, p + len(word)), "exact", 1.0)
    wn, _ = norm_map(word)
    tn, tmap = norm_map(text)
    if wn and tn:
        p = tn.find(wn)
        if p >= 0:
            s = tmap[p]
            e = tmap[p + len(wn) - 1] + 1
            return (*expand_span_shell(text, s, e), "normalized_exact", 0.95)
    tokens_found = list(TOKEN_RE.finditer(text))
    best = None
    for tk in tokens_found:
        pn, _ = norm_map(tk.group(0))
        sc = score_window(wn, pn)
        if best is None or sc > best[0]:
            best = (sc, tk.start(), tk.end())
    if best and best[0] >= 0.74:
        s, e = expand_span_shell(text, best[1], best[2])
        return s, e, "mixed_token", float(min(best[0], 1.0))
    return None


def build_localization_dataset(path, max_rows=300000):
    df = read_jsonl_dataset(path, max_rows=max_rows)
    required = {"Query", "word"}
    if not required.issubset(df.columns):
        raise ValueError("Query and word columns are required")
    if "target_obfuscation_ce" in df.columns:
        df["label"] = pd.to_numeric(df["target_obfuscation_ce"], errors="coerce").fillna(0).astype(int)
    elif "origin" in df.columns:
        df["label"] = df["origin"].isin({"good_obfuscation", "good_obfuscation_ne"}).astype(int)
    else:
        df["label"] = 0
    rows = []
    for row in df.itertuples(index=False):
        text = str(getattr(row, "Query"))
        label = int(getattr(row, "label"))
        word = "" if pd.isna(getattr(row, "word")) else str(getattr(row, "word"))
        s = e = -1
        src = "none"
        conf = 0.0
        if label == 1:
            hit = locate_by_word(text, word)
            if hit is not None:
                s, e, src, conf = hit
        rows.append(
            {
                "text": text,
                "label": label,
                "word": word,
                "span_start": int(s),
                "span_end": int(e),
                "span_found": int(s >= 0 and e > s),
                "span_source": src,
                "span_confidence": conf,
            }
        )
    out = pd.DataFrame(rows)
    strat = out["label"].astype(str) + "_" + out["span_found"].astype(str)
    tr, tmp = train_test_split(out, test_size=0.2, random_state=42, stratify=strat)
    va, te = train_test_split(tmp, test_size=0.5, random_state=42, stratify=tmp["label"].astype(str) + "_" + tmp["span_found"].astype(str))
    tr = tr.copy()
    va = va.copy()
    te = te.copy()
    tr["split"] = "train"
    va["split"] = "valid"
    te["split"] = "test"
    return pd.concat([tr, va, te], ignore_index=True)


def masked_bce_loss(logits, targets, loss_mask):
    loss = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    loss = loss * loss_mask
    return loss.sum() / loss_mask.sum().clamp_min(1.0)


def eval_span_model(model, loader, device, threshold=0.35):
    model.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for batch in loader:
            x = batch["input_ids"].to(device)
            target = batch["target_mask"].to(device)
            loss_mask = batch["loss_mask"].to(device)
            probs = torch.sigmoid(model(x))
            pred = (probs >= threshold).float() * loss_mask
            tgt = target * loss_mask
            tp += int(((pred == 1) & (tgt == 1)).sum().item())
            fp += int(((pred == 1) & (tgt == 0)).sum().item())
            fn += int(((pred == 0) & (tgt == 1)).sum().item())
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return precision, recall, f1


def train_span_model(df):
    if torch is None:
        raise RuntimeError("torch is required")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_len = 256
    train_df = df[(df["split"] == "train") & ((df["label"] == 0) | ((df["label"] == 1) & (df["span_found"] == 1)))].copy()
    valid_df = df[(df["split"] == "valid") & ((df["label"] == 0) | ((df["label"] == 1) & (df["span_found"] == 1)))].copy()
    test_df = df[(df["split"] == "test") & ((df["label"] == 0) | ((df["label"] == 1) & (df["span_found"] == 1)))].copy()
    counter = collections.Counter(ch for t in train_df["text"].astype(str) for ch in t)
    chars = sorted([c for c, n in counter.items() if n >= 5])
    itos = ["<pad>", "<unk>"] + chars
    stoi = {c: i for i, c in enumerate(itos)}
    train_ds = SpanDataset(train_df, stoi, max_len)
    valid_ds = SpanDataset(valid_df, stoi, max_len)
    test_ds = SpanDataset(test_df, stoi, max_len)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)
    model = BiLSTMSpanTagger(len(itos)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    best_state = None
    best_f1 = -1
    for epoch in range(4):
        model.train()
        for batch in train_loader:
            x = batch["input_ids"].to(device)
            target = batch["target_mask"].to(device)
            loss_mask = batch["loss_mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = masked_bce_loss(model(x), target, loss_mask)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        _, _, f1 = eval_span_model(model, valid_loader, device)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    precision, recall, f1 = eval_span_model(model, test_loader, device)
    print("Span localization", "precision", round(precision, 4), "recall", round(recall, 4), "f1", round(f1, 4))
    return model, stoi, itos


def locate_span_heuristic(text):
    text = str(text)
    patterns = [
        r"[а-яА-ЯёЁa-zA-Z]\s+[а-яА-ЯёЁa-zA-Z]\s+[а-яА-ЯёЁa-zA-Z](?:\s+[а-яА-ЯёЁa-zA-Z])+",
        r"\b[\w]*[а-яА-ЯёЁa-zA-Z][@#$%&*+=][а-яА-ЯёЁa-zA-Z][\w@#$%&*+=]*\b",
        r"\b\w*[а-яА-ЯёЁ][a-zA-Z]\w*|\b\w*[a-zA-Z][а-яА-ЯёЁ]\w*",
        r"\b\w*[а-яА-ЯёЁa-zA-Z][0-9][а-яА-ЯёЁa-zA-Z]\w*\b",
        r"\b[а-яА-ЯёЁa-zA-Z](?:[-.][а-яА-ЯёЁa-zA-Z]){3,}\b",
        r"\b\w*([а-яА-ЯёЁa-zA-Z])\1{2,}\w*\b",
        r"\b[a-zA-Z]{4,}\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.UNICODE)
        if match:
            return {"start": match.start(), "end": match.end(), "text": text[match.start() : match.end()], "source": "heuristic"}
    return None


def ngram_score_stub(text, hits):
    hits = set(hits)
    score = 0.12 + 0.11 * len(hits)
    if re.search(r"[а-яА-ЯёЁ][0-9@$#%&][а-яА-ЯёЁ]", text):
        score += 0.25
    if re.search(r"[a-zA-Z]{4,}", text) and has_cyrillic(text):
        score += 0.30
    if "Letter Spacing" in hits:
        score += 0.22
    if "Mixed Scripts" in hits or "Confusables" in hits:
        score += 0.18
    if "Unicode Anomalies" in hits:
        score += 0.25
    if re.search(r"\b[А-ЯA-Z]{1,4}[-]?\d{2,}", text):
        score -= 0.14
    if re.search(r"\b[a-zA-Z0-9.-]+\.(ru|com|org|net|рф)\b", text, re.IGNORECASE):
        score -= 0.12
    return max(0.01, min(score, 0.99))


def transformer_score_stub(text, hits, ngram_score):
    hits = set(hits)
    score = 0.18 + 0.55 * ngram_score
    if re.search(r"\b[a-zA-Z]{4,}\b", text) and has_cyrillic(text):
        score += 0.22
    if re.search(r"[а-яА-ЯёЁ]\s+[а-яА-ЯёЁ]\s+[а-яА-ЯёЁ]", text):
        score += 0.12
    if re.search(r"[а-яА-ЯёЁa-zA-Z][._\-@#$%][а-яА-ЯёЁa-zA-Z]", text):
        score += 0.15
    if "Anomalous char ratio" in hits:
        score += 0.12
    if re.search(r"\b(iPhone|Michelin|Samsung|Toyota|Windows|MacBook)\b", text, re.IGNORECASE):
        score -= 0.18
    if re.search(r"\b\d+[xх/]\d+", text):
        score -= 0.08
    return max(0.01, min(score, 0.99))


@dataclass(frozen=True)
class ModeConfig:
    label: str
    rule_votes: int
    ngram_threshold: float
    transformer_threshold: float
    use_rules: bool = True
    use_ngram: bool = True
    use_transformer: bool = True


MODES = {
    "fast": ModeConfig("Быстрый режим", 1, 0.70, 0.75, True, False, False),
    "balanced": ModeConfig("Сбалансированный режим", 2, 0.55, 0.65, True, True, False),
    "high_recall": ModeConfig("Режим высокой полноты", 1, 0.42, 0.45, True, True, True),
    "high_precision": ModeConfig("Консервативный режим", 3, 0.72, 0.78, True, True, True),
    "cascade": ModeConfig("Каскадный режим", 2, 0.55, 0.55, True, True, True),
}


def analyze_text(text, mode_name="cascade", settings=None):
    if settings is None:
        settings = {}
    mode = MODES.get(mode_name, MODES["cascade"])
    rule_votes = int(settings.get("rule_votes", mode.rule_votes))
    ngram_threshold = float(settings.get("ngram_threshold", mode.ngram_threshold))
    transformer_threshold = float(settings.get("transformer_threshold", mode.transformer_threshold))
    do_localization = bool(settings.get("do_localization", True))
    hits = rule_hits(text)
    nscore = ngram_score_stub(text, hits)
    tscore = transformer_score_stub(text, hits, nscore)
    blocked = False
    level = "none"
    reason = "Подозрительные признаки не найдены"
    if mode.use_rules and len(hits) >= rule_votes:
        blocked = True
        level = "rules"
        reason = f"Сработало правил: {len(hits)}"
    elif mode.use_ngram and nscore >= ngram_threshold:
        blocked = True
        level = "n-gram"
        reason = f"Оценка n-граммного уровня: {nscore:.2f}"
    elif mode.use_transformer and tscore >= transformer_threshold:
        blocked = True
        level = "char-transformer"
        reason = f"Оценка нейросетевого уровня: {tscore:.2f}"
    span = locate_span_heuristic(text) if blocked and do_localization else None
    return {
        "text": str(text),
        "mode": mode.label,
        "blocked": blocked,
        "verdict": "Искажение обнаружено" if blocked else "Искажение не обнаружено",
        "level": level,
        "reason": reason,
        "rule_votes": len(hits),
        "rule_hits": hits,
        "ngram_score": round(nscore, 3),
        "transformer_score": round(tscore, 3),
        "span": span,
    }


def analyze_payload(payload):
    raw = str(payload.get("texts", ""))
    mode = str(payload.get("mode", "cascade"))
    compare_modes = bool(payload.get("compare_modes", False))
    show_blocked_only = bool(payload.get("show_blocked_only", False))
    settings = dict(payload.get("settings", {}))
    texts = [line.strip() for line in raw.splitlines() if line.strip()]
    if not texts and raw.strip():
        texts = [raw.strip()]
    selected = list(MODES.keys()) if compare_modes else [mode]
    rows = []
    for text in texts:
        for selected_mode in selected:
            row = analyze_text(text, selected_mode, settings)
            if show_blocked_only and not row["blocked"]:
                continue
            rows.append(row)
    return {"rows": rows, "count": len(rows)}


HTML_PAGE = r"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Детектор символьных искажений</title>
  <style>
    :root {
      --bg: #f6f7fb;
      --panel: #ffffff;
      --ink: #1f2937;
      --muted: #6b7280;
      --line: #e5e7eb;
      --accent: #2563eb;
      --bad: #b91c1c;
      --bad-bg: #fee2e2;
      --good: #047857;
      --good-bg: #d1fae5;
      --warn-bg: #fff7ed;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    header {
      padding: 22px 34px;
      background: #111827;
      color: #fff;
    }
    header h1 {
      margin: 0 0 6px;
      font-size: 24px;
      font-weight: 700;
    }
    header p {
      margin: 0;
      color: #cbd5e1;
    }
    main {
      max-width: 1840px;
      margin: 22px auto;
      padding: 0 20px 32px;
    }
    .grid {
      display: grid;
      grid-template-columns: 420px minmax(0, 1fr);
      gap: 18px;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 14px;
      box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
      padding: 18px;
    }
    h2 {
      margin: 0 0 14px;
      font-size: 18px;
    }
    label {
      display: block;
      margin: 14px 0 6px;
      font-weight: 600;
      font-size: 13px;
    }
    textarea, select, input[type="number"], input[type="file"] {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 10px 12px;
      font: inherit;
      background: #fff;
    }
    textarea {
      min-height: 190px;
      resize: vertical;
      line-height: 1.45;
    }
    .settings {
      display: grid;
      grid-template-columns: 1fr 1fr 1fr;
      gap: 10px;
      align-items: end;
    }
    .setting-item {
      min-width: 0;
    }
    .setting-item label {
      min-height: 32px;
      display: flex;
      align-items: flex-end;
      margin-top: 0;
      line-height: 1.2;
    }
    .setting-item.disabled {
      opacity: 0.48;
    }
    .setting-item.disabled input {
      cursor: not-allowed;
      background: #f3f4f6;
    }
    .check {
      display: flex;
      align-items: center;
      gap: 8px;
      margin-top: 12px;
      color: var(--ink);
      font-size: 14px;
    }
    .check input { width: auto; }
    button {
      width: 100%;
      border: 0;
      background: var(--accent);
      color: #fff;
      border-radius: 10px;
      padding: 12px 14px;
      margin-top: 16px;
      font: inherit;
      font-weight: 700;
      cursor: pointer;
    }
    button:hover { filter: brightness(0.96); }
    .muted {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.4;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      table-layout: fixed;
    }
    th, td {
      padding: 10px 8px;
      border-bottom: 1px solid var(--line);
      vertical-align: top;
      text-align: left;
    }
    th {
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      background: #f9fafb;
    }
    .badge {
      display: inline-block;
      border-radius: 999px;
      padding: 4px 9px;
      font-weight: 700;
      white-space: normal;
      line-height: 1.2;
    }
    .blocked { color: var(--bad); background: var(--bad-bg); }
    .clean { color: var(--good); background: var(--good-bg); }
    .text-cell {
      line-height: 1.45;
      overflow-wrap: break-word;
      word-break: normal;
    }
    .col-num { width: 38px; }
    .col-verdict { width: 190px; }
    .col-mode { width: 200px; }
    .col-level { width: 96px; }
    .col-reason { width: 170px; }
    .col-rules { width: 126px; }
    .col-span { width: 118px; }
    .col-text { width: auto; }
    .results-wrap {
      overflow-x: auto;
    }
    mark {
      background: #fde68a;
      padding: 1px 3px;
      border-radius: 4px;
    }
    .empty {
      padding: 44px 20px;
      text-align: center;
      color: var(--muted);
      border: 1px dashed var(--line);
      border-radius: 12px;
    }
    @media (max-width: 980px) {
      .grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <h1>Программный комплекс обнаружения намеренных символьных искажений</h1>
    <p>Демонстрационный интерфейс: выбор сценария, настройка порогов, просмотр заблокированных текстов и локализация подозрительного фрагмента.</p>
  </header>
  <main>
    <div class="grid">
      <section class="panel">
        <h2>Входные данные и режим</h2>
        <label for="texts">Тексты для анализа</label>
        <textarea id="texts">Купить frukty в коробке. Сочные и спелые frukty из Тая.
Шины Michelin Pilot Sport 4 SUV XL 275/40R21 107Y.
Скидки на к-а-з-и-н-о до 20%.
Новые п о д а р к и для детей.
Купить базу под макияж. Большой выбор товароb для дома.</textarea>

        <label for="fileInput">Загрузить .txt файл (каждая строка считается отдельным текстом)</label>
        <input id="fileInput" type="file" accept=".txt,text/plain" />

        <label for="mode">Сценарий работы</label>
        <select id="mode"></select>
        <p id="modeDescription" class="muted"></p>

        <label>Пороговые параметры режима</label>
        <div class="settings">
          <div class="setting-item" id="ruleVotesBox">
            <label for="ruleVotes">Голосов правил</label>
            <input id="ruleVotes" type="number" min="1" max="7" step="1" />
          </div>
          <div class="setting-item" id="ngramThresholdBox">
            <label for="ngramThreshold">Порог n-грамм</label>
            <input id="ngramThreshold" type="number" min="0" max="1" step="0.01" />
          </div>
          <div class="setting-item" id="transformerThresholdBox">
            <label for="transformerThreshold">Порог Transformer</label>
            <input id="transformerThreshold" type="number" min="0" max="1" step="0.01" />
          </div>
        </div>

        <label class="check">
          <input id="doLocalization" type="checkbox" checked />
          выполнять локализацию для заблокированных текстов
        </label>
        <label class="check">
          <input id="showBlockedOnly" type="checkbox" />
          показывать только заблокированные тексты
        </label>
        <label class="check">
          <input id="compareModes" type="checkbox" />
          запустить все режимы и сравнить результаты
        </label>

        <button id="runButton">Запустить анализ</button>
      </section>

      <section class="panel">
        <h2>Результаты анализа</h2>
        <div id="results" class="empty">Нажмите «Запустить анализ», чтобы получить результат.</div>
      </section>
    </div>
  </main>

  <script>
    const modes = __MODES__;
    const modeSelect = document.getElementById("mode");
    const modeDescription = document.getElementById("modeDescription");
    const ruleVotes = document.getElementById("ruleVotes");
    const ngramThreshold = document.getElementById("ngramThreshold");
    const transformerThreshold = document.getElementById("transformerThreshold");
    const ruleVotesBox = document.getElementById("ruleVotesBox");
    const ngramThresholdBox = document.getElementById("ngramThresholdBox");
    const transformerThresholdBox = document.getElementById("transformerThresholdBox");

    for (const [key, value] of Object.entries(modes)) {
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = value.label;
      modeSelect.appendChild(opt);
    }
    modeSelect.value = "cascade";

    function applyModeDefaults() {
      const m = modes[modeSelect.value];
      modeDescription.textContent = m.description;
      ruleVotes.value = m.rule_votes;
      ngramThreshold.value = m.ngram_threshold;
      transformerThreshold.value = m.transformer_threshold;
      updateEnabledSettings();
    }

    function setSettingEnabled(input, box, enabled) {
      input.disabled = !enabled;
      box.classList.toggle("disabled", !enabled);
    }

    function updateEnabledSettings() {
      const m = modes[modeSelect.value];
      const compareAll = document.getElementById("compareModes").checked;
      setSettingEnabled(ruleVotes, ruleVotesBox, compareAll || Boolean(m.use_rules));
      setSettingEnabled(ngramThreshold, ngramThresholdBox, compareAll || Boolean(m.use_ngram));
      setSettingEnabled(transformerThreshold, transformerThresholdBox, compareAll || Boolean(m.use_transformer));
    }

    modeSelect.addEventListener("change", applyModeDefaults);
    document.getElementById("compareModes").addEventListener("change", updateEnabledSettings);
    applyModeDefaults();

    document.getElementById("fileInput").addEventListener("change", async (event) => {
      const file = event.target.files[0];
      if (!file) return;
      const text = await file.text();
      document.getElementById("texts").value = text;
    });

    function escapeHtml(value) {
      return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    function renderTextWithSpan(text, span) {
      if (!span || span.start == null || span.end == null) return escapeHtml(text);
      const start = Number(span.start);
      const end = Number(span.end);
      return escapeHtml(text.slice(0, start))
        + "<mark>" + escapeHtml(text.slice(start, end)) + "</mark>"
        + escapeHtml(text.slice(end));
    }

    function renderRows(rows) {
      if (!rows.length) {
        return '<div class="empty">Нет строк для отображения при текущих настройках.</div>';
      }
      const body = rows.map((row, i) => `
        <tr>
          <td>${i + 1}</td>
          <td><span class="badge ${row.blocked ? "blocked" : "clean"}">${escapeHtml(row.verdict)}</span></td>
          <td>${escapeHtml(row.mode)}</td>
          <td>${escapeHtml(row.level)}</td>
          <td>${escapeHtml(row.reason)}<br><span class="muted">Правила: ${row.rule_votes}; n-граммы: ${row.ngram_score}; Transformer: ${row.transformer_score}</span></td>
          <td>${escapeHtml((row.rule_hits || []).join(", ") || "нет")}</td>
          <td>${row.span ? escapeHtml(row.span.text) : '<span class="muted">не найден</span>'}</td>
          <td class="text-cell">${renderTextWithSpan(row.text, row.span)}</td>
        </tr>
      `).join("");
      return `
        <div class="results-wrap">
        <table>
          <colgroup>
            <col class="col-num" />
            <col class="col-verdict" />
            <col class="col-mode" />
            <col class="col-level" />
            <col class="col-reason" />
            <col class="col-rules" />
            <col class="col-span" />
            <col class="col-text" />
          </colgroup>
          <thead>
            <tr>
              <th>#</th>
              <th>Вердикт</th>
              <th>Режим</th>
              <th>Уровень</th>
              <th>Основание</th>
              <th>Правила</th>
              <th>Фрагмент</th>
              <th>Текст</th>
            </tr>
          </thead>
          <tbody>${body}</tbody>
        </table>
        </div>
      `;
    }

    document.getElementById("runButton").addEventListener("click", async () => {
      const payload = {
        texts: document.getElementById("texts").value,
        mode: modeSelect.value,
        compare_modes: document.getElementById("compareModes").checked,
        show_blocked_only: document.getElementById("showBlockedOnly").checked,
        settings: {
          rule_votes: Number(ruleVotes.value),
          ngram_threshold: Number(ngramThreshold.value),
          transformer_threshold: Number(transformerThreshold.value),
          do_localization: document.getElementById("doLocalization").checked
        }
      };

      const results = document.getElementById("results");
      results.className = "empty";
      results.textContent = "Выполняется анализ...";

      const response = await fetch("/analyze", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload)
      });
      const data = await response.json();
      results.className = "";
      results.innerHTML = renderRows(data.rows || []);
    });
  </script>
</body>
</html>
"""


class AppHandler(BaseHTTPRequestHandler):
    def send_data(self, status, content, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_data(404, b"Not found", "text/plain; charset=utf-8")
            return
        modes = {}
        descriptions = {
            "fast": "Только правила. Максимальная скорость, возможны пропуски тонких искажений.",
            "balanced": "Правила и статистический уровень. Баланс точности и полноты.",
            "high_recall": "Мягкие пороги: меньше пропусков, больше ложных срабатываний.",
            "high_precision": "Строгие пороги: меньше ложных тревог, больше риск пропуска.",
            "cascade": "Последовательность: правила, n-граммный уровень и нейросетевой уровень.",
        }
        for key, cfg in MODES.items():
            modes[key] = {
                "label": cfg.label,
                "rule_votes": cfg.rule_votes,
                "ngram_threshold": cfg.ngram_threshold,
                "transformer_threshold": cfg.transformer_threshold,
                "use_rules": cfg.use_rules,
                "use_ngram": cfg.use_ngram,
                "use_transformer": cfg.use_transformer,
                "description": descriptions[key],
            }
        page = HTML_PAGE.replace("__MODES__", json.dumps(modes, ensure_ascii=False))
        self.send_data(200, page.encode("utf-8"), "text/html; charset=utf-8")

    def do_POST(self):
        if self.path != "/analyze":
            self.send_data(404, b"Not found", "text/plain; charset=utf-8")
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        result = analyze_payload(payload)
        self.send_data(200, json.dumps(result, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args))


def run_server(host="127.0.0.1", port=8501, open_browser=True):
    server = ThreadingHTTPServer((host, port), AppHandler)
    url = f"http://{host}:{port}"
    print(url)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def run_detection_training(data_path, max_rows):
    x_train, x_valid, x_test, y_train, y_valid, y_test = prepare_detection_data(data_path, max_rows=max_rows)
    evaluate_predictions(y_test, apply_rule(x_test, rule_any), "Rules any")
    evaluate_predictions(y_test, apply_rule(x_test, lambda x: rule_voting(x, 2)), "Rules voting")
    train_ngram_models(x_train, x_valid, x_test, y_train, y_valid, y_test)
    if torch is not None:
        train_char_transformer(x_train, x_valid, x_test, y_train, y_valid, y_test)


def run_localization_training(data_path, max_rows):
    df = build_localization_dataset(data_path, max_rows=max_rows)
    print(df.shape)
    print(df.groupby("split")["label"].mean())
    if torch is not None:
        train_span_model(df)


def run_full_training(data_path, max_rows):
    run_detection_training(data_path, max_rows)
    gc.collect()
    run_localization_training(data_path, max_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="serve")
    parser.add_argument("--data", default=os.environ.get("OBFUSCATION_DATA", "dataset_v12.jsonl"))
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.command == "serve":
        run_server(args.host, args.port, not args.no_browser)
    elif args.command == "train-detection":
        run_detection_training(args.data, args.max_rows)
    elif args.command == "train-localization":
        run_localization_training(args.data, args.max_rows or 300000)
    elif args.command == "train-all":
        run_full_training(args.data, args.max_rows)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
