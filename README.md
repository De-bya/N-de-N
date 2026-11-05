# N de N — Que veut dire « de » ?

## Le problème

En français, on relie très souvent deux noms avec « de ». Pourtant, ce petit mot ne veut pas
toujours dire la même chose :

| Expression | Ce que « de » exprime |
|---|---|
| saucisse **de** Toulouse | l'**origine** : la saucisse vient de Toulouse |
| tabouret **de** bois | la **matière** : le tabouret est fait en bois |
| coque **du** bateau | une **partie** : la coque fait partie du bateau |
| fusil **du** soldat | la **possession** : le fusil appartient au soldat |
| portrait **de** Van Gogh | l'**auteur** : Van Gogh a peint le portrait |
| photo **d'une** famille | une **représentation** : la photo montre une famille |
| photo **de** famille | un **thème** : une photo « de famille », comme un genre |

Un humain comprend tout de suite la différence. Pour un ordinateur, « tabouret de bois » et
« saucisse de Toulouse » ont exactement la même forme : un nom, « de », un autre nom.

**Le but du projet : apprendre à un programme à deviner quelle relation se cache derrière
« A de B ».** Nous utilisons les 15 types de relations définis dans l'article de recherche
de H. Guenoune et M. Lafourcade (IC@PFIA 2024), dont ce projet reprend le travail.

## L'idée : regarder ce que l'on sait des mots

Pour deviner la relation, le programme ne regarde pas la phrase : il regarde **ce qu'on sait
de A et de B**.

Ces connaissances viennent de **JeuxDeMots**, un grand réseau de mots construit par des
milliers de joueurs. On y trouve des millions de liens comme :

- « bois » **est une** matière ;
- « Toulouse » **est une** ville ;
- « coque » **fait partie d'un** bateau.

Pour chaque mot, le programme rassemble ces informations dans une sorte de **fiche
d'identité** (on parle de « signature ») :

- **ce qu'est le mot** : un tabouret est un meuble, un objet ;
- **sa catégorie générale** : objet concret, lieu, personne, chose abstraite ;
- **les rôles qu'il joue souvent** : « Toulouse » est souvent un lieu, « boulanger » est souvent un auteur ;
- **les liens directs entre A et B** : JeuxDeMots sait parfois déjà que la coque fait partie du bateau ;
- **la petite grammaire autour** : « photo **d'une** famille » n'a pas le même sens que « photo **de** famille ».

## Comment le programme apprend

1. **On crée des exemples.** Avec des IA génératives, nous avons écrit 2164 expressions
   « A de B », puis nous les avons vérifiées une par une. Chacune est rangée avec sa
   relation (entre 133 et 154 exemples par relation).
2. **On construit les fiches d'identité** de tous les mots, avec JeuxDeMots.
3. **Le programme apprend** sur une partie des exemples (1352). Il découvre seul quelles
   informations comptent. Par exemple, quand B est une ville et qu'il n'y a pas d'article,
   c'est souvent une origine.
4. **On le teste** sur les 812 autres exemples, qu'il n'a jamais vus, et on compte ses bonnes
   réponses.

## Comment ça marche, en détail

**Les traits.** Chaque expression devient un vecteur d'environ 150 traits non nuls, tous calculés
avec l'API JeuxDeMots. Les familles H, SST, TRT et DEF sont celles de l'article.

| Famille | Ce qu'elle décrit | Relation JeuxDeMots utilisée |
|---|---|---|
| H | les 40 hyperonymes les plus forts (« tabouret » → meuble, siège) | `r_isa` |
| SST | la catégorie générale (`_INFO-SEM-PLACE`, `_INFO-SEM-THING-CONCRETE`…) | `r_infopot` |
| TRT | combien de fois le mot participe à chaque type de relation (lieu, partie, agent, matière…) | 36 types de relations |
| POS | catégorie, genre, nombre, et le lemme pour un pluriel (« chevaux » → « cheval ») | `r_pos`, `r_lemma` |
| AB | les relations qui relient directement A et B (« coque » → `r_holo` → « bateau ») | toutes |
| DEF | l'article devant B : présent ou non, défini ou non, nom propre ou non | — (tiré de l'expression) |

Les poids de JeuxDeMots sont passés en log(1 + poids), et les relations de poids négatif sont
ignorées. La famille AB n'est pas utilisée dans l'article : nous donnons donc les résultats
avec et sans elle.

**Le modèle.** Une régression logistique multinomiale (scikit-learn) apprend un poids pour
chaque trait et chaque relation. Chaque bloc de traits (A, B, liens A→B, article) est
normalisé séparément, pour qu'aucun ne domine parce qu'il a plus de traits. La force de la
régularisation (C = 50) a été choisie en validation croisée : avec C = 3, le modèle restait trop
prudent (0,902 contre 0,910). Pour comparer,
nous avons aussi réimplémenté GRASP-it, l'algorithme à règles de l'article : chaque exemple
devient une règle, les règles proches fusionnent, et une expression reçoit la relation de la
règle la plus proche (similarité cosinus).

**La rapidité.** Les fiches d'identité sont calculées une fois et gardées en cache. Pour un mot
inconnu, les requêtes JeuxDeMots partent en parallèle avec une limite de 0,8 seconde. La
prédiction utilise un modèle allégé (numpy seul), qui se charge en 0,14 seconde.

## Les résultats

**Avec les mêmes informations que l'article, notre programme obtient un F1 de 0,885, contre 0,795
pour l'article.** En ajoutant les liens directs entre A et B, il monte à 0,900 : il trouve la
bonne relation pour 731 des 812 expressions de test (90 %).

Le score F1 combine deux questions : quand le programme répond une relation, a-t-il raison
(précision) ? Et retrouve-t-il tous les exemples de cette relation (rappel) ? 1 serait parfait.
C'est la moyenne sur les 15 relations (F1 macro), comme dans l'article.

### Vue d'ensemble

| | Article (GRASP-it) | Nous, sans liens A→B | Nous, avec liens A→B |
|---|---|---|---|
| Précision | 80,3 % | 88,7 % | **90,1 %** |
| Rappel | 79,8 % | 88,5 % | **90,1 %** |
| **F1 macro** | 0,795 | 0,885 | **0,900** |
| Exemples d'entraînement / de test | 750 / 450 | 1352 / 812 | 1352 / 812 |
| Temps d'apprentissage | — | 6 s | 6 s |
| Temps de réponse (mots connus) | 206 ms * | 4,5 ms | 4,5 ms |

\* L'article mesure 92,78 s pour classer ses 450 exemples de test, soit environ 206 ms par expression.

### Ce que chaque famille d'informations apporte

On ajoute les familles une par une, comme dans les tableaux 2 et 4 de l'article (F1 macro sur
le test) :

| Informations utilisées | Article (GRASP-it) | Notre GRASP-it | **Notre programme** |
|---|---|---|---|
| H (hyperonymes) | 0,653 | 0,537 | **0,748** |
| H + SST | 0,691 | 0,549 | **0,786** |
| H + TRT | 0,767 | 0,612 | **0,846** |
| H + TRT + SST | 0,772 | 0,653 | **0,861** |
| H + TRT + SST + DEF | 0,795 | 0,658 | **0,874** |
| + POS | — | — | **0,885** |
| + liens A→B | — | — | **0,900** |
| liens A→B seuls | — | — | 0,504 |

- **Notre programme fait mieux que l'article à chaque ligne**, de 8 à 10 points.
- **TRT est la famille la plus utile** (+10 points par rapport à H seul), comme dans l'article.
- **L'article devant B (DEF) aide** : +1,3 point. C'est lui qui sépare « photo de famille »
  (thème) de « photo d'une famille » (représentation).
- **Les liens directs A→B n'apportent que 1,5 point**, et seuls ils ne font que 0,50. Le gain ne
  vient donc pas du fait que JeuxDeMots « connaît déjà la réponse », mais de la façon
  d'apprendre.
- **Notre réimplémentation de GRASP-it** suit la même progression que l'article, mais avec des
  scores plus bas. Notre corpus est différent, et l'article ne précise pas tous les détails de
  l'algorithme. À données égales, la régression logistique gagne 22 points sur GRASP-it.

### Stabilité

Le découpage entraînement / test pourrait favoriser un modèle par hasard. Nous avons donc refait
l'évaluation en validation croisée sur les 2164 exemples (5 découpages différents) :
F1 = **0,904 ± 0,015** sans liens A→B, et **0,914 ± 0,016** avec. Les résultats sur le test fixe
sont confirmés.

### Relation par relation, comparé à l'article

F1 de notre programme sans liens A→B (mêmes informations que l'article), face au tableau 4 de
l'article :

| Relation | Article | Nous | Écart |
|---|---|---|---|
| Caractéristique | 0,59 | **0,97** | +0,38 |
| Conséquence | 0,69 | **0,92** | +0,23 |
| Qui subit l'action (patient) | 0,71 | **0,86** | +0,15 |
| Possession | 0,69 | **0,85** | +0,16 |
| Représentation | 0,82 | **0,93** | +0,11 |
| Matière | 0,83 | **0,93** | +0,10 |
| Auteur / créateur | 0,77 | **0,86** | +0,09 |
| Instrument | 0,84 | **0,91** | +0,07 |
| Lieu | 0,80 | **0,85** | +0,05 |
| Qui fait l'action (agent) | 0,79 | **0,84** | +0,05 |
| Thème (topic) | 0,77 | **0,81** | +0,04 |
| Lien social | 0,92 | **0,94** | +0,02 |
| Quantité | 0,84 | **0,85** | +0,01 |
| Origine | **0,95** | 0,91 | −0,04 |
| Partie d'un tout | **0,90** | 0,85 | −0,05 |
| **Moyenne** | 0,795 | **0,885** | +0,09 |

- **13 relations sur 15 progressent.** Le plus grand gain porte sur la caractéristique,
  la relation la plus faible de l'article (0,59 → 0,97) : les types sémantiques SST signalent
  bien les mots abstraits comme « sagesse » ou « cruauté ».
- **Origine et partie d'un tout restent un peu en dessous** de l'article.
- **Les liens A→B aident surtout la partie d'un tout** (0,85 → 0,92, grâce à `r_holo` dans
  JeuxDeMots) et l'auteur (0,86 → 0,95). Ils font en revanche un peu baisser le lien social
  (0,94 → 0,90) et la conséquence (0,92 → 0,90), d'où un gain total modeste.

### Les erreurs les plus fréquentes

Sur les 81 erreurs du programme avec liens A→B :

| Attendu → prédit | Nombre | Exemples |
|---|---|---|
| agent → patient | 7 | jugement du tribunal, croissance des plantes |
| instrument → thème | 4 | tenue de travail, salle d'opération |
| quantité → matière | 4 | pelote de laine, cuillère de sirop |
| origine → lieu | 3 | bœuf de Kobe, cigares de La Havane |
| thème → instrument | 3 | rayon de bricolage, permis de chasse |

Les erreurs se font entre relations proches par le sens :
- **Agent et patient** se distinguent par le rôle de B dans l'action, pas par ce qu'est B :
  dans « dressage du chiot », le chiot subit l'action.
- **Lieu et origine** ont les mêmes B (des lieux) : seule la nature de A les sépare.
- **Quantité et matière** se ressemblent quand A est un contenant ou une forme (« pelote de
  laine ») : la laine est à la fois ce qui est compté et ce dont la pelote est faite.
- **Certains exemples sont ambigus**, ou annotés de façon inégale dans le corpus : « permis de
  chasse » est annoté thème, mais « permis de conduire » instrument.

## Exemple

```
> photo d'une famille
photo d'une famille  =>  r_depict (Dépiction, 100%)
      +2.12  AB|r_depict      ← JeuxDeMots sait qu'une photo peut représenter une famille
      +2.06  DEF|NoDef        ← « une » : on parle d'une famille précise

> photo de famille
photo de famille  =>  r_topic (Topic, 97%)
```

Le programme peut aussi **expliquer sa réponse** en montrant les indices qui l'ont décidé
(les commentaires après « ← » sont ajoutés ici pour la lecture).
Quand il hésite, il propose deux relations, par exemple « lieu OU origine ».

## Les 15 relations

| Relation | Exemple |
|---|---|
| Conséquence | dégâts de la tempête |
| Caractéristique | sagesse du vieillard |
| Matière | cuillère de bois |
| Origine | vin de France |
| Thème (topic) | film d'horreur |
| Représentation | peinture d'un paysage |
| Partie d'un tout | coque du bateau |
| Lieu | tour de Pise |
| Qui fait l'action (agent) | travail de l'ouvrier |
| Qui subit l'action (patient) | travail du bois |
| Instrument | clé de la porte |
| Possession | fusil du soldat |
| Quantité | brin d'herbe |
| Lien social | mère de Lucie |
| Auteur / créateur | portrait de Van Gogh |

## Ses limites

- **Les exemples ont été générés par IA.** Ils sont plus « propres » que de vraies phrases
  tirées de textes, donc le score serait sans doute plus bas sur des textes réels.
- **Certaines expressions ont deux sens possibles.** « Désert d'Algérie » est à la fois un lieu
  et une partie de l'Algérie, mais chaque exemple n'a qu'une seule bonne réponse.
- **Un mot a parfois plusieurs sens** (« coque » : de bateau, ou d'œuf). Le programme ne sait
  pas toujours lequel est utilisé.

## Essayer

```bash
pip install -r requirements.txt
python -X utf8 src/predict.py "tabouret de bois" --explain
python -X utf8 src/predict.py -i
```

La deuxième commande prédit une expression et explique la réponse. La troisième ouvre un mode
où l'on tape les expressions une par une.

## Pour aller plus loin

| Dossier / fichier | Contenu |
|---|---|
| `data/corpus/` | les 2164 exemples, un fichier par relation (`A de B \| relation`) |
| `src/predict.py` | le programme qui répond |
| `src/features.py` | la construction des fiches d'identité à partir de JeuxDeMots |
| `src/models.py`, `src/train.py` | l'apprentissage |
| `src/evaluate.py` | le calcul des scores et la comparaison avec l'article |
| `src/corpus.py`, `src/build_features.py` | la vérification des exemples et la préparation des données |

Le dossier `cache/` (environ 1,2 Go de réponses de JeuxDeMots) n'est pas dans le dépôt.
`python -X utf8 src/build_features.py` le reconstruit en 40 minutes environ.

## Référence

H. Guenoune, M. Lafourcade, *Extraction automatique de règles pour la détermination de types
de relations sémantiques dans les constructions génitives en français*, IC@PFIA 2024.
JeuxDeMots : https://www.jeuxdemots.org
