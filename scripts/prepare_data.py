"""Convertit WiNER-fr (format brat) en fichiers CoNLL au schéma BIO.

Usage : python scripts/prepare_data.py CHEMIN/VERS/WiNER-fr

Deux étapes, dans cet ordre :
1. On élimine les types qui ne nous intéressent pas (Event, Hour, Product) :
   on ne garde que PER, ORG, LOC, DATE.
2. Parmi les entités restantes, on ne fait pas d'imbrication : si deux entités
   se recouvrent, on garde le span le plus large
   ("tribunal de Paris" = ORG, "Paris" à l'intérieur n'est pas annoté).
Conséquence voulue : une entité gardée qui était imbriquée dans un type éliminé
reste annotée ("Trophée NHK 2018" est un Event éliminé ; NHK reste ORG, 2018 reste DATE).
- Découpage par document (pas par phrase) : 80 % train, 10 % dev, 10 % test.
"""
import random
import re
import sys
from collections import Counter
from pathlib import Path

TYPES = {"Person": "PER", "Organization": "ORG", "Location": "LOC", "Date": "DATE"}
TOKEN = re.compile(r"\w+['’](?=\w)|\w+(?:-\w+)*|[^\w\s]")
SENTENCE_END = {".", "!", "?"}
SEED = 42


def read_entities(ann_path):
    spans = []
    for line in ann_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("T"):
            continue
        _, info, _ = line.split("\t")
        if ";" in info:  # entité discontinue : rare, ignorée
            continue
        kind, start, end = info.split()
        if kind in TYPES:
            spans.append((int(start), int(end), TYPES[kind]))
    # garder les entités les plus externes
    spans.sort(key=lambda s: (s[0], -s[1]))
    outer, last_end = [], -1
    for start, end, kind in spans:
        if start >= last_end:
            outer.append((start, end, kind))
            last_end = end
    return outer


def to_sentences(text, spans):
    """Renvoie une liste de phrases, chaque phrase = liste de (token, étiquette)."""
    sentences, misaligned = [], 0
    for paragraph in re.finditer(r"[^\n]+", text):
        tokens = [(m.group(), paragraph.start() + m.start(), paragraph.start() + m.end())
                  for m in TOKEN.finditer(paragraph.group())]
        labels = ["O"] * len(tokens)
        for start, end, kind in spans:
            inside = [i for i, (_, s, e) in enumerate(tokens) if s >= start and e <= end]
            if not inside:
                continue
            if tokens[inside[0]][1] != start or tokens[inside[-1]][2] != end:
                misaligned += 1
            labels[inside[0]] = f"B-{kind}"
            for i in inside[1:]:
                labels[i] = f"I-{kind}"
        current = []
        for i, (tok, _, _) in enumerate(tokens):
            current.append((tok, labels[i]))
            next_label = labels[i + 1] if i + 1 < len(tokens) else "O"
            if tok in SENTENCE_END and not next_label.startswith("I-"):
                sentences.append(current)
                current = []
        if current:
            sentences.append(current)
    # écarter les "phrases" sans aucun mot (le tiret qui suit la date de la dépêche)
    sentences = [s for s in sentences if any(re.search(r"\w", tok) for tok, _ in s)]
    return sentences, misaligned


def main(winer_dir):
    winer_dir = Path(winer_dir)
    docs, misaligned_total = [], 0
    for txt in sorted(winer_dir.glob("20*/*/*.txt")):
        text = txt.read_text(encoding="utf-8")
        spans = read_entities(txt.with_suffix(".ann"))
        sentences, misaligned = to_sentences(text, spans)
        misaligned_total += misaligned
        docs.append((txt.stem, sentences))

    random.Random(SEED).shuffle(docs)
    n = len(docs)
    splits = {"train": docs[: int(0.8 * n)], "dev": docs[int(0.8 * n): int(0.9 * n)], "test": docs[int(0.9 * n):]}

    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(exist_ok=True)
    for name, split_docs in splits.items():
        split_docs.sort()
        labels = Counter()
        n_sent = 0
        with open(out_dir / f"winer_{name}.conll", "w", encoding="utf-8") as f:
            for doc_id, sentences in split_docs:
                f.write(f"# doc = {doc_id}\n")
                for sentence in sentences:
                    n_sent += 1
                    for tok, lab in sentence:
                        f.write(f"{tok}\t{lab}\n")
                        labels[lab] += 1
                    f.write("\n")
        n_tok = sum(labels.values())
        ents = {k: labels[f"B-{k}"] for k in ["PER", "ORG", "LOC", "DATE"]}
        print(f"{name:<6} {len(split_docs):>5} docs {n_sent:>6} phrases {n_tok:>7} tokens  "
              f"O = {100 * labels['O'] / n_tok:.1f} %  entités {ents}")
    print(f"Entités dont les bornes ne tombent pas sur des tokens : {misaligned_total}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "WiNER-fr")
