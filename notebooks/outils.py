"""Fonctions communes aux notebooks : chargement des données et évaluation.

Rien à modifier ici : les notebooks importent ces fonctions.
"""
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

from seqeval.metrics import classification_report, f1_score
from seqeval.scheme import IOB2

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_FILE = Path(__file__).resolve().parent.parent / "resultats.csv"
TYPES = ["PER", "ORG", "LOC", "DATE"]


def load_conll(split):
    """Charge data/winer_<split>.conll.

    Renvoie une liste de phrases ; chaque phrase est un couple (tokens, étiquettes).
    """
    sentences, tokens, labels = [], [], []
    for line in open(DATA_DIR / f"winer_{split}.conll", encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("#"):
            continue
        if not line:
            if tokens:
                sentences.append((tokens, labels))
            tokens, labels = [], []
            continue
        token, label = line.split("\t")
        tokens.append(token)
        labels.append(label)
    if tokens:
        sentences.append((tokens, labels))
    return sentences


def show(tokens, labels, gold=None):
    """Affiche une phrase avec ses entités entre crochets : [Raymond Kopa : PER]."""
    def render(labs):
        out, i = [], 0
        while i < len(tokens):
            if labs[i].startswith("B-") or (labs[i].startswith("I-") and (i == 0 or labs[i - 1] == "O")):
                kind, j = labs[i][2:], i + 1
                while j < len(tokens) and labs[j] == f"I-{kind}":
                    j += 1
                out.append(f"[{' '.join(tokens[i:j])} : {kind}]")
                i = j
            else:
                out.append(tokens[i])
                i += 1
        return " ".join(out)
    if gold is None:
        print(render(labels))
    else:
        print("référence :", render(gold))
        print("modèle    :", render(labels))


def token_accuracy(gold, pred):
    pairs = [(g, p) for gs, ps in zip(gold, pred) for g, p in zip(gs, ps)]
    return sum(g == p for g, p in pairs) / len(pairs)


def evaluate(gold, pred, name=None, save=True):
    """Compare des étiquettes prédites à la référence.

    gold, pred : listes de listes d'étiquettes BIO (une liste par phrase).
    Affiche l'accuracy par token, puis precision, recall et F1 par entité
    (une entité ne compte que si sa frontière ET son type sont exacts).
    Si name est donné, ajoute une ligne au tableau resultats.csv.
    """
    acc = token_accuracy(gold, pred)
    micro = f1_score(gold, pred, average="micro", mode="strict", scheme=IOB2, zero_division=0)
    macro = f1_score(gold, pred, average="macro", mode="strict", scheme=IOB2, zero_division=0)
    print(f"Accuracy par token : {acc:.3f}")
    print(f"F1 par entité      : micro {micro:.3f}   macro {macro:.3f}\n")
    print(classification_report(gold, pred, mode="strict", scheme=IOB2, digits=3, zero_division=0))
    if name and save:
        save_result(name, acc, micro, macro)


def save_result(name, acc, micro, macro):
    new = not RESULTS_FILE.exists()
    rows = []
    if not new:
        rows = [r for r in csv.DictReader(open(RESULTS_FILE, encoding="utf-8")) if r["modèle"] != name]
    rows.append({"modèle": name, "accuracy": f"{acc:.3f}", "f1_micro": f"{micro:.3f}",
                 "f1_macro": f"{macro:.3f}", "date": datetime.now().strftime("%d/%m %H:%M")})
    with open(RESULTS_FILE, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["modèle", "accuracy", "f1_micro", "f1_macro", "date"])
        writer.writeheader()
        writer.writerows(rows)


def results_table():
    """Affiche le tableau des résultats accumulés au fil des notebooks."""
    if not RESULTS_FILE.exists():
        print("Aucun résultat pour l'instant.")
        return
    rows = list(csv.DictReader(open(RESULTS_FILE, encoding="utf-8")))
    print(f"{'modèle':<50}{'accuracy':>10}{'F1 micro':>10}{'F1 macro':>10}")
    for r in rows:
        print(f"{r['modèle']:<50}{r['accuracy']:>10}{r['f1_micro']:>10}{r['f1_macro']:>10}")


def errors(sentences, pred, n=10, kind=None):
    """Affiche n phrases où le modèle se trompe (éventuellement sur un type donné)."""
    shown = 0
    for (tokens, gold), p in zip(sentences, pred):
        if gold == p:
            continue
        if kind and not any(kind in g or kind in q for g, q in zip(gold, p) if g != q):
            continue
        show(tokens, p, gold)
        print()
        shown += 1
        if shown >= n:
            break


def bootstrap_f1(gold, pred, n=1000, seed=0):
    """Intervalle de confiance à 95 % du F1 micro par entité, par bootstrap sur les phrases.

    On tire n fois, avec remise, autant de phrases que le test en contient,
    et on recalcule le F1 à chaque tirage (Efron et Tibshirani, 1993).
    """
    import random
    from seqeval.scheme import Entities, IOB2
    # Même règle que evaluate() : mode strict, schéma IOB2 (un I- sans B- n'est pas une entité).
    gold_ents = Entities(gold, IOB2).entities
    pred_ents = Entities(pred, IOB2).entities
    counts = []
    for ge, pe in zip(gold_ents, pred_ents):
        ge = {e.to_tuple()[1:] for e in ge}
        pe = {e.to_tuple()[1:] for e in pe}
        counts.append((len(ge & pe), len(pe - ge), len(ge - pe)))
    rng = random.Random(seed)
    scores = []
    for _ in range(n):
        tp = fp = fn = 0
        for _ in range(len(counts)):
            a, b, c = counts[rng.randrange(len(counts))]
            tp += a; fp += b; fn += c
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    scores.sort()
    return scores[int(0.025 * n)], scores[int(0.975 * n)]


def label_counts(sentences):
    return Counter(lab for _, labs in sentences for lab in labs)


# ---------------------------------------------------------------------------
# Jeudi : comparer une annotation produite par un LLM à la référence
# ---------------------------------------------------------------------------
import difflib
import re

TOKEN = re.compile(r"\w+['’](?=\w)|\w+(?:-\w+)*|[^\w\s]")
BRACKET = re.compile(r"\[([^\[\]]+?)\s*:\s*([A-Za-zÉé]+)\s*\]")
TYPE_ALIASES = {"PER": "PER", "PERS": "PER", "PERSON": "PER", "PERSONNE": "PER",
                "ORG": "ORG", "ORGANISATION": "ORG", "ORGANIZATION": "ORG",
                "LOC": "LOC", "LIEU": "LOC", "LOCATION": "LOC", "GPE": "LOC",
                "DATE": "DATE"}


def get_document(split, doc_id):
    """Renvoie les phrases (tokens, étiquettes) d'un document de WiNER."""
    sentences, current, tokens, labels = [], None, [], []
    for line in open(DATA_DIR / f"winer_{split}.conll", encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("# doc = "):
            current = line[8:]
            continue
        if current != doc_id:
            continue
        if not line:
            if tokens:
                sentences.append((tokens, labels))
            tokens, labels = [], []
        else:
            t, l = line.split("\t")
            tokens.append(t)
            labels.append(l)
    if tokens and current == doc_id:
        sentences.append((tokens, labels))
    return sentences


def parse_bracketed(text):
    """Transforme « [Raymond Kopa : PER] a joué… » en tokens et étiquettes BIO.

    Renvoie aussi la liste des types inconnus rencontrés (MISC, EVENT…).
    """
    tokens, labels, unknown = [], [], []
    position = 0
    for m in BRACKET.finditer(text):
        for t in TOKEN.findall(text[position:m.start()]):
            tokens.append(t)
            labels.append("O")
        entity_tokens = TOKEN.findall(m.group(1))
        kind = TYPE_ALIASES.get(m.group(2).upper())
        if kind is None:
            unknown.append(f"[{m.group(1)} : {m.group(2)}]")
        for k, t in enumerate(entity_tokens):
            tokens.append(t)
            labels.append("O" if kind is None else ("B-" if k == 0 else "I-") + kind)
        position = m.end()
    for t in TOKEN.findall(text[position:]):
        tokens.append(t)
        labels.append("O")
    return tokens, labels, unknown


def align_to_gold(gold_tokens, tokens, labels):
    """Reporte les étiquettes du LLM sur les tokens de la référence.

    Le LLM réécrit parfois le texte : les tokens modifiés, ajoutés ou supprimés
    sont comptés et reçoivent l'étiquette O.
    """
    aligned = ["O"] * len(gold_tokens)
    matcher = difflib.SequenceMatcher(a=gold_tokens, b=tokens, autojunk=False)
    changed = 0
    for op, a1, a2, b1, b2 in matcher.get_opcodes():
        if op == "equal":
            aligned[a1:a2] = labels[b1:b2]
        else:
            changed += max(a2 - a1, b2 - b1)
    # une entité coupée par l'alignement ne doit pas commencer par I-
    for i, lab in enumerate(aligned):
        if lab.startswith("I-") and (i == 0 or aligned[i - 1][2:] != lab[2:]):
            aligned[i] = "B-" + lab[2:]
    return aligned, changed


def score_llm_answer(answer, sentences, name=None):
    """Évalue une réponse de LLM (texte annoté entre crochets) sur un document."""
    gold_tokens = [t for tokens, _ in sentences for t in tokens]
    gold_labels = [l for _, labels in sentences for l in labels]
    tokens, labels, unknown = parse_bracketed(answer)
    aligned, changed = align_to_gold(gold_tokens, tokens, labels)
    print(f"Tokens de la référence : {len(gold_tokens)}   tokens dans la réponse : {len(tokens)}")
    print(f"Tokens réécrits, ajoutés ou supprimés par le LLM : {changed}")
    if unknown:
        print(f"Types hors schéma (comptés comme O) : {', '.join(unknown[:10])}")
    print()
    evaluate([gold_labels], [aligned], name=name)
    return aligned


def entity_differences(sentences, predicted):
    """Liste les entités de la référence et du LLM qui ne coïncident pas."""
    from seqeval.metrics.sequence_labeling import get_entities
    tokens = [t for toks, _ in sentences for t in toks]
    gold = {(s, e, k) for k, s, e in get_entities([l for _, labs in sentences for l in labs])}
    pred = {(s, e, k) for k, s, e in get_entities(predicted)}
    for s, e, k in sorted(gold - pred):
        print(f"manquée ou différente  [{' '.join(tokens[s:e + 1])} : {k}]")
    for s, e, k in sorted(pred - gold):
        print(f"proposée par le LLM    [{' '.join(tokens[s:e + 1])} : {k}]")


def train_crf(train_sentences):
    """Le CRF du notebook 2, pour comparer au LLM sur les mêmes textes."""
    import sklearn_crfsuite

    def feats(tokens, i):
        w = tokens[i]
        f = {"token": w.lower(), "majuscule": w[0].isupper(), "tout_majuscules": w.isupper(),
             "nombre": w.isdigit(), "suffixe3": w[-3:].lower(), "debut_phrase": i == 0}
        for d in (-2, -1, 1, 2):
            j = i + d
            f[f"token{d:+d}"] = tokens[j].lower() if 0 <= j < len(tokens) else "<bord>"
        return {k: str(v) for k, v in f.items()}

    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=100, all_possible_transitions=True)
    crf.fit([[feats(t, i) for i in range(len(t))] for t, _ in train_sentences], [l for _, l in train_sentences])
    return lambda tokens: crf.predict([[feats(tokens, i) for i in range(len(tokens))]])[0]
