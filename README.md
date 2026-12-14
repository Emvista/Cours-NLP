# Modèles supervised, évaluation et LLM : TD des 15 et 17 décembre 2026

Suite du TD [Données et annotation](https://github.com/fredericsaudemont/supdeweb-donnees-annotation) du 10 décembre. Une seule tâche pendant les deux jours : **reconnaître les entités nommées** PER (personne), ORG (organisation), LOC (lieu) et DATE, comme vous l'avez fait à la main dans INCEpTION. Chaque séance passe un nouveau modèle sur le même corpus, avec la même mesure, et le compare aux précédents.

| Séance | Notebooks | Où |
| :---- | :---- | :---- |
| Mardi 15/12 : modèles supervised et évaluation | 01 à 04 | en local, sauf 04 sur Colab |
| Jeudi 17/12 : LLM pour le NLP | 05 (06 en bonus) | en local, avec le chat public d'un LLM |

## Installation (en local)

Python 3.10 ou plus récent, environ 50 Mo à télécharger.

```bash
git clone https://github.com/Emvista/Cours-NLP
cd Cours-NLP
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

Ouvrez les notebooks **depuis le dossier `notebooks/`** : ils importent `outils.py` et lisent les données dans `data/`.

Sans installation possible : ouvrez les notebooks 01 à 03 dans Colab et ajoutez une première cellule `!git clone https://github.com/Emvista/Cours-NLP && cd Cours-NLP && pip install -q -r requirements.txt`, puis `%cd Cours-NLP/notebooks`.

## Le corpus

[WiNER-fr](https://github.com/YoannDupont/WiNER-fr) (Yoann Dupont) : 1 191 dépêches de Wikinews en français, de 2016 à 2018, annotées à la main en entités nommées. Textes sous CC BY 2.5 (licence de Wikinews à leur publication), annotations sous CC BY 4.0. Vos lots du 10 décembre en étaient tirés.

`scripts/prepare_data.py` le convertit au format BIO, une étiquette par token :

- on élimine d'abord les types qui ne nous intéressent pas : 4 types gardés sur 7 (Event, Hour et Product deviennent O) ;
- pas d'imbrication : s'il reste des entités imbriquées, on garde le span le plus large ([tribunal de Paris : ORG], pas Paris seul) ;
- découpage **par document**, avec une seed fixe : 80 % train, 10 % dev, 10 % test.

| | documents | phrases | tokens | entités |
| :---- | ----: | ----: | ----: | ----: |
| train | 952 | 11 042 | 251 314 | 16 346 |
| dev | 119 | 1 412 | 31 543 | 2 076 |
| test | 120 | 1 628 | 38 450 | 2 670 |

Les fichiers `data/winer_*.conll` sont déjà fournis : inutile de relancer le script.

## Mardi : modèles supervised et évaluation

Chaque évaluation ajoute une ligne au fichier `resultats.csv`, à la racine du dépôt : c'est le tableau de la journée. `results_table()` l'affiche.

### Notebook 1 : données et évaluation

La notion de token (≠ mot), le format BIO, la répartition des étiquettes, puis trois baselines : prédire « O » partout, une règle « majuscule = lieu », la memorization baseline. On y fixe la mesure : **F1 par entité**, une entité ne comptant que si sa frontière et son type sont exacts (la règle de votre Sheet d'accord du 10 décembre).

*À vous* : améliorer la règle.

### Notebook 2 : Bag of Words, Logistic Regression et CRF

Un token décrit par des features (le token lui-même, ses voisins, sa forme), vectorisé en 105 000 dimensions sparse. Logistic Regression (et ses weights, lisibles), puis CRF, qui apprend aussi les transitions entre étiquettes. Analyse d'erreurs : frontière, type, oubli, fausse alarme.

On lit les erreurs sur le **dev**, et l'on calcule un intervalle de confiance par bootstrap pour savoir si un écart entre deux modèles est réel.

*À vous* : ajouter une feature et mesurer sur le **dev**, jamais sur le test.

### Notebook 3 : static embeddings

Les vecteurs de spaCy (`fr_core_news_md`) : voisins, analogies, la limite d'un vecteur unique par mot. Un k-means vraiment unsupervised : les mots sont choisis sans regarder les annotations, qui ne servent qu'après coup à interpréter les clusters ; le résultat varie avec la seed. Les embeddings comme features d'un classifieur. Un modèle pre-trained sur un autre schéma, appliqué tel quel.

### Notebook 4 : CamemBERT (Colab, GPU)

[Ouvrir dans Colab](https://colab.research.google.com/github/Emvista/Cours-NLP/blob/main/notebooks/04_camembert_colab.ipynb), puis Exécution > Modifier le type d'exécution > GPU T4.

Le modèle déjà fine-tuned sur WiNER est téléchargé depuis la [Release v1](https://github.com/Emvista/Cours-NLP/releases) du dépôt. Sous-mots, évaluation sur le même test, vecteurs de « Paris » qui changent d'une phrase à l'autre.

## Jeudi : LLM pour le NLP

Pas d'API ni de clé : vous utilisez le chat public d'un LLM de votre choix (ChatGPT, Le Chat, Claude, Gemini, DeepSeek…). Notez toujours **le LLM, sa version et la date**. Une **nouvelle conversation pour chaque essai**.

Apportez votre **guide d'annotation v2** du 10 décembre.

### Notebook 5 : le LLM comme annotateur

Trois dépêches du test, trois prompts (zero-shot, votre guide, trois exemples). Le LLM renvoie le texte avec les entités entre crochets, `[Jo Cox : PER]` ; vous collez sa réponse et le notebook la compare à la référence. Il compte aussi les tokens réécrits par le LLM et les types hors schéma. Comparaison avec le CRF de mardi. Puis votre propre prompt D : réglé sur deux dépêches du dev, appliqué une seule fois à une dépêche du test jamais lue, comme on règle un modèle sur le dev avant de le mesurer sur le test. Enfin, accord du LLM avec lui-même (le même prompt deux fois).

### Notebook 6 (bonus) : des labels à l'ontologie

Les modèles produisent des labels simples (PER, ORG, LOC, DATE). Un **mapping appliqué en inférence** les traduit en classes de l'ontologie du 10 décembre (`data/ontologie_base.ttl`) : `PER → Entité > Personne`. Changer d'ontologie ou de vocabulaire (par exemple schema.org) revient à changer la table, sans réentraîner le modèle. Le notebook applique le CRF de mardi au test, produit les triplets, repère les individus qui reçoivent deux classes disjointes, et écrit un fichier à ouvrir dans Protégé (HermiT). En bonus : comparer avec un LLM qui écrirait lui-même le Turtle.

## Livrables

| Livrable | Notebook |
| :---- | :---- |
| `resultats.csv` complété, avec la ligne CamemBERT | 1 à 4 |
| Une feature ajouté au CRF et son F1 sur le dev | 2 |
| Les réponses du LLM collées, avec le nom du LLM, la date et le mode raisonnement ; le journal du prompt D | 5 |
| Bonus : `ontologie_avec_predictions.ttl` ouvert dans Protégé, avec la liste des incohérences et leur cause | 6 |

## Structure

```
Cours-NLP/
├── README.md                       énoncé
├── CORRIGE.md                      réponses attendues, publiées à la fin du cours
├── LECTURES.md                     articles de référence
├── requirements.txt
├── data/
│   ├── winer_train.conll           corpus au format BIO (token<TAB>étiquette)
│   ├── winer_dev.conll
│   ├── winer_test.conll
│   └── ontologie_base.ttl          ontologie du 10 décembre, en Turtle
├── notebooks/
│   ├── outils.py                   chargement des données et évaluation
│   ├── 01_donnees_et_evaluation.ipynb
│   ├── 02_sac_de_mots_logreg_crf.ipynb
│   ├── 03_embeddings_statiques.ipynb
│   ├── 04_camembert_colab.ipynb
│   ├── 05_llm_annotateur.ipynb
│   └── 06_mapping_ontologie.ipynb
├── scripts/
│   └── prepare_data.py             WiNER (brat) vers BIO
└── enseignant/
    └── entrainement_camembert.ipynb   fine-tuning de CamemBERT (Colab, une fois)
```

## Variance et seeds

La Logistic Regression et le CRF sont déterministes. k-means et CamemBERT ne le sont pas : centres ou weights initialisés au hasard, exemples mélangés au hasard. Deux runs avec des seeds différentes donnent des scores légèrement différents (jusqu'à un point de F1 en NER selon Reimers et Gurevych, 2017). On fait en général plusieurs runs et on rapporte la moyenne et l'écart-type.

## Licences

Code : MIT. Données dérivées de WiNER-fr : textes Wikinews CC BY 2.5, annotations CC BY 4.0 (Yoann Dupont) ; conversion au format BIO et réduction à 4 types par ce dépôt.
