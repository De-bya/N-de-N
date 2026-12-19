# Carnet de projet — questions guides G1 à G52

Pour chaque question : la réponse en quelques lignes, puis la **preuve** (mesure, calcul, sortie
du programme). Les chiffres viennent de [reports/socle.md](reports/socle.md) et
[reports/variantes.md](reports/variantes.md), sauf mention contraire. Les commandes citées se
lancent depuis la racine du dépôt.

Légende : ✅ répondu avec preuve · 🟡 répondu, preuve à compléter · ⬜ à faire .

---

## Semaine 1 — Linguistique des « A de B » (thème L)

**G1. « De » ne dit presque rien : qu'est-ce qui détermine la relation ?** ✅
Le sens de A et de B. « De » ne fait que relier les deux noms. La relation vient de ce que
sont A et B (un objet et une matière, une partie et un tout, une action et son acteur), et un
peu du déterminant devant B.
*Preuve :* toutes nos expressions ont la même forme ; le système ne regarde que les signatures
de A et de B, plus DEF, et atteint 0,84 de F1 (régression logistique).

**G2. « La mère de Lucie » et « le nuage de Lucie » : où est portée la relation ?** ✅
« Mère » est un nom **relationnel** : il appelle lui-même un complément (on est toujours la mère
de quelqu'un), donc la relation est portée par A. « Nuage » est un nom **sortal** : il désigne
une chose autonome, et la relation avec Lucie dépend du contexte (le nuage qu'elle regarde,
qu'elle dessine…). Sans contexte, on ne peut paraphraser que « la mère de Lucie ».
*Preuve :* `python -X utf8 -m adeb.predict "mère de Lucie" "nuage de Lucie"` donne lien social
à 99 % pour la première, et auteur à 90 % pour la seconde : le système force une classe là où
un humain hésiterait.

**G3. « Photo de famille » et « photo d'une famille » ?** ✅
Thème pour la première (une photo « du genre famille »), représentation pour la seconde (une
photo qui montre une famille précise). L'indice est **le déterminant** : il vient de la
morphosyntaxe de l'expression, pas du réseau lexical. C'est le rôle du trait DEF.
*Preuve :* les deux sont dans notre corpus, étiquetées `r_topic` et `r_depict` ; DEF est calculé
par [adeb/preprocess.py](adeb/preprocess.py).

**G4. Annoter 30 exemples à deux, kappa de Cohen.** ⬜
À faire en groupe : chacun annote les mêmes 30 exemples, puis on calcule
κ = (accord observé − accord attendu) / (1 − accord attendu) et on liste les désaccords. Pour
un cas comme « portrait de sa mère » (représentation, possession ou auteur), l'évaluation
devrait accepter plusieurs réponses : c'est le F1 top-2 du test caché.

**G5. Expressions figurées ou lexicalisées ?** 🟡
« Homme de paille », « écran de fumée » : le sens n'est pas la somme des parties, donc la
typologie ne s'applique pas. L'article les exclut, nous aussi.
*À compléter :* relire le corpus pour repérer celles qui seraient passées (par exemple les
noms composés comme « pomme de terre »).

**G6. « Travail du bois » et « travail de l'ouvrier » ?** ✅
Patient pour le bois (il subit l'action), agent pour l'ouvrier (il la fait). La différence ne
se voit pas dans la forme : il faut savoir que l'ouvrier est un humain qui agit et que le bois
est une matière qu'on transforme. « Travail du ciment » reste ambigu.
*Preuve :* `adeb.predict` donne patient à 97 % et agent à 97 %. Agent ↔ patient reste
pourtant une des confusions les plus fréquentes (36 sur les 5 découpages).

**G7. « Avocat d'une femme battue », « chef du groupe » ?** ✅
La relation est portée par A, qui est un nom relationnel (on est avocat *de quelqu'un*, chef
*de quelque chose*). Les deux relèvent du lien social (LS).

## Semaine 2 — La base de connaissances (thème K)

**G8. Structure de JeuxDeMots, polysémie ?** ✅
Un graphe orienté : des nœuds (termes), des arcs typés (plus de 100 types de relations) et
pondérés (poids positif = vrai, négatif = faux). Un terme polysémique a des **raffinements**
(« avocat>fruit », « avocat>justice ») ; nous les ramenons au terme simple, donc la signature
mélange les sens.
*Preuve :* `clean()` dans [adeb/kb.py](adeb/kb.py) ; la signature d'« avocat » a 96 symboles,
où se mélangent le fruit et le métier.

**G9. r_isa et r_hypo ?** ✅
`r_isa` va du particulier vers le général (vélo → véhicule) ; `r_hypo` fait l'inverse. Pour
monter vers les hyperonymes, on suit `r_isa`.
*Preuve :* `hypernyms(term, depth)` dans [adeb/kb.py](adeb/kb.py) fait un parcours en largeur
sur `r_isa` ; testé sur la mini-KB (vélo → véhicule → objet) dans
[tests/test_kb.py](tests/test_kb.py).

**G10. Relation JDM de chaque type, suffixe -1 ?** ✅
Chaque type porte le nom d'une relation JDM (`r_holo`, `r_lieu`, `r_own-1`…). Le suffixe -1
signifie la relation **inverse** : `r_own(x, y)` veut dire « x possède y », donc dans « fusil du
soldat » on a `r_own-1(fusil, soldat)` : le fusil est possédé par le soldat.

**G11. Relations rares dans le graphe, caractérisation et origine ?** ✅
Prédiction : la caractérisation (A abstrait, hyperonymes pauvres) devait être difficile.
Pourtant, un type rare dans le graphe peut être bien reconnu : la classification ne cherche
pas l'arc A → B, elle compare les signatures, et les B d'« origine » sont toujours des lieux.
*Preuve :* F1 du socle : caractérisation 0,746, origine 0,756, parmi les meilleures (moyenne
0,619). Avec la régression logistique, la caractérisation monte à 0,946.

**G12. « Film » et « films » ?** ✅
JDM ne donne pas les mêmes relations aux deux formes : sans lemmatisation, « liste de films »
serait comparée avec une signature plus pauvre. Nous ajoutons la signature du lemme à celle
de la forme fléchie.
*Preuve :* signatures de 98 et 128 symboles ; cosinus 0,92 grâce à l'ajout du lemme. Testé dans
[tests/test_signature.py](tests/test_signature.py) (« vélos » hérite de « vélo »).

## Semaine 3 — Données et prétraitement (thème D)

**G13. Pourquoi un corpus hors de JDM ? Risques d'un corpus généré par IA ?** ✅
Si les exemples venaient des arcs de JDM, on apprendrait à retrouver ce que la base contient
déjà : c'est circulaire. Risques d'un corpus généré : doublons, formulations répétitives,
exemples trop « propres », erreurs de classe.
*Preuve :* notre corpus est généré par IA ; `python -X utf8 -m adeb.corpus` vérifie le format et
élimine les doublons (2164 expressions uniques).

**G14. Combien d'exemples ? Pourquoi un test équilibré ?** ✅
15 × 50 = 750 pour l'apprentissage, 15 × 30 = 450 pour le test. Un test équilibré donne le même
poids à chaque relation et rend le rappel macro égal à l'exactitude (G31).
*Preuve :* `stratified_split` dans [adeb/data.py](adeb/data.py), testé dans
[tests/test_evaluate.py](tests/test_evaluate.py).

**G15. « Lunettes de soleil de marque » ?** ✅
Deux coupures possibles : « lunettes | soleil de marque » et « lunettes de soleil | marque ».
On garde la première dont A et B existent dans la KB. Si les deux sont valides, on garde la
première (de gauche à droite) : c'est un [Choix].
*Preuve :* `choose_split` dans [adeb/preprocess.py](adeb/preprocess.py), avec 3 cas testés.

**G16. Nom propre inconnu de la base ?** 🟡
Il faudrait le remplacer par une entité du même type bien représentée (« Lucie » → « Marie »).
Nous ne l'avons pas implémenté : JDM connaît déjà la plupart des prénoms et des lieux.
*Preuve :* « Lucie » a une signature de 50 symboles. Sur un découpage, aucune expression de
test n'a de terme inconnu.

**G17. Ajouter des exemples presque identiques ?** ✅
Cela gonfle le corpus sans apporter d'information nouvelle, et ralentit l'apprentissage.
Ce qui aide, ce sont des exemples variés.
*Preuve :* `python -X utf8 -m adeb.corpus` élimine les doublons exacts : le corpus compte 2164
expressions uniques.

## Semaine 4 — Signatures de termes (thème S)

**G18. Signature de « vélo », pourquoi le terme lui-même ?** ✅
« Vélo » : 85 symboles (le terme, 37 hyperonymes, 5 types sémantiques, 6 catégories
grammaticales, 36 comptes de relations). Le terme est dans sa propre signature pour qu'un
hyponyme comme « VTT » (dont la signature contient `isa:vélo`) ressemble à une règle apprise
sur « vélo ».
*Preuve :* « VTT » a bien `isa:vélo` et `isa:véhicule` ; testé dans
[tests/test_signature.py](tests/test_signature.py).

**G19. Que sont les TRT ?** ✅
Pour chaque type de relation, le nombre d'arcs qui entrent ou sortent du terme. Ils décrivent
les **rôles** habituels du terme (souvent un lieu, souvent une partie…), utiles pour un nom
abstrait aux hyperonymes pauvres.
*Preuve (expérience 1) :* H seul 0,495 ; H + SST 0,527 (+3,2 points) ; H + TRT 0,574
(+7,9 points). TRT est la famille qui apporte le plus.

**G20. Le trait DEF ?** ✅
Deux symboles : y a-t-il un déterminant (Det), est-il défini (Def) ? « Chat du rabbin » :
Det et Def (du = de + le). « Écran de cinéma » : ni l'un ni l'autre. « Tableau de Chagall » :
pas de déterminant, mais compté défini, car c'est un nom propre.
*Preuve :* testé dans [tests/test_preprocess.py](tests/test_preprocess.py).

## Semaine 5 — Vecteurs et similarité (thème S)

**G21. Le cosinus.** ✅
cos(u, v) = u·v / (‖u‖ ‖v‖). Si on multiplie u par k > 0, le numérateur et ‖u‖ sont tous deux
multipliés par k : le cosinus ne change pas. Pour deux vecteurs de même norme, il vaut
u·v / ‖u‖². Ajouter à u des symboles absents de v augmente ‖u‖ sans changer u·v : le cosinus
baisse.
*Preuve :* trois tests dans [tests/test_grasp.py](tests/test_grasp.py) (valeurs connues,
invariance, baisse).

**G22. Coût du produit scalaire creux ?** ✅
Avec des dictionnaires : on parcourt le plus petit et on cherche chaque symbole dans l'autre,
soit O(min(m, n)). Avec des listes triées : fusion des deux listes, O(m + n).
*Preuve :* en Python, sur deux vecteurs de 46 et 66 symboles, 10 µs avec des dictionnaires
contre 31 µs avec des listes triées.

**G23. Fusion de deux signatures ?** ✅
Nous faisons la **somme** des vecteurs : un symbole commun voit son poids additionné, un
symbole propre à l'un est gardé. L'union simple perdrait les fréquences, l'intersection serait
trop stricte.
*Preuve :* test « fusion commutative » dans [tests/test_grasp.py](tests/test_grasp.py).

## Semaine 6 — Règles, fusion, classification (thème F)

**G24. Règle, fusion, seuil ?** ✅
Une règle ⟨sL, sR, type, w⟩ : une signature pour A, une pour B, une relation, un nombre de
fusions. Deux règles sont fusionnables si elles ont le même type et sont assez proches (nous
avons réglé le critère en CV). On ne fusionne pas deux types différents, sinon la règle ne
saurait plus quelle relation prédire. Le seuil 0,5 vient de l'article.
*Preuve :* F1 en CV selon le seuil : 0,659 à 0,2 ; 0,652 à 0,4 ; 0,608 à 0,5 ; 0,558 à 0,6.
Chez nous, 0,5 n'est pas optimal.

**G25. Ordre des exemples ?** ✅
Oui, le modèle change : la fusion est gloutonne, une règle fusionne avec la plus proche
*parmi celles déjà créées*. Un autre ordre crée d'autres règles.
*Preuve :* 5 ordres par découpage (nous en avons fait 5, pas 20) : écart-type de 0,004 à 0,015,
écart min–max jusqu'à 4 points.
*Remède (variante A1) :* fusionner toujours le couple le plus proche (clustering agglomératif,
[adeb/tree.py](adeb/tree.py)). Le résultat ne dépend plus de l'ordre (vérifié par un test) :
F1 0,726 ± 0,022, au niveau de GRASP-it réglé.

**G26. Nombre maximal de règles ?** ✅
Chaque fusion retire une règle active et en crée une nouvelle ; on part de n règles et on
peut fusionner au plus n − 1 fois. Total au plus n + (n − 1) = 2n − 1 règles. Pour n = 50 et
15 types : au plus 15 × 99 = 1485. Après Trim, il reste n − (nombre de fusions) règles par type.
*Preuve :* 1157 règles mesurées sans Trim, 343 avec Trim ; borne testée dans
[tests/test_grasp.py](tests/test_grasp.py).

**G27. Le poids w ?** ✅
w compte les fusions, donc à peu près le nombre d'exemples couverts. On pourrait favoriser les
règles bien appuyées, par exemple score × log(1 + w) (variante A4). Non testé.

**G28. Taille des signatures et temps ?** ✅
Les règles fusionnées sont plus grandes, mais moins nombreuses.
*Preuve :* un exemple fait 132 symboles en moyenne ; une règle fait 208 symboles sans Trim et
148 avec Trim (règles de GRASP-it à seuil 0,5) ; GRASP-it réglé : 16 règles de 2576 symboles.
Temps de classification : 0,48 ms sans Trim, 0,30 ms avec Trim.

**G29. Score d'une règle ?** ✅
score = ½ (cos(s(A), sL) + cos(s(B), sR)). Le minimum exigerait que A **et** B ressemblent ; le
produit pénaliserait encore plus une seule mauvaise moitié (variante C2, non testée).

## Semaine 7 — Évaluation (thème E)

**G30. Précision, rappel, F1 ?** ✅
Pour une classe c : P = VP / (VP + FP), R = VP / (VP + FN), F1 = 2PR / (P + R). La moyenne
harmonique est tirée vers la plus petite des deux valeurs : on ne peut pas avoir un bon F1 en
sacrifiant la précision ou le rappel.
*Preuve :* notre F1 macro est comparé à celui de scikit-learn dans
[tests/test_evaluate.py](tests/test_evaluate.py).

**G31. Moyenne des rappels = exactitude sur un test équilibré ?** ✅
Avec 30 exemples par classe, R_c = VP_c / 30. La moyenne vaut (1/15) Σ VP_c / 30 = Σ VP_c / 450,
c'est-à-dire l'exactitude. Ce n'est pas vrai pour la précision, car le dénominateur (nombre de
prédictions de la classe) varie.
*Preuve :* testé dans [tests/test_evaluate.py](tests/test_evaluate.py).

**G32. Les trois expériences ?** ✅
L'ordre H < H+SST < H+TRT < H+TRT+SST < +DEF est retrouvé (0,495 → 0,619). DEF ne dégrade pas
Agent et Patient chez nous (+0,005, +0,004), contrairement à l'article. Trim améliore le F1
chez nous (0,644 contre 0,619).
*Preuve :* [reports/socle.md](reports/socle.md).

**G33. Les fuites possibles du test ?** ✅
Régler un seuil, C, une pondération (IDF), une liste de noms ou un critère en regardant le
test ; calculer un IDF sur le test ; utiliser des traits qui contiennent la réponse (AB). Nous
réglons tout en CV sur l'entraînement, et AB est exclu.
*Changement d'avis :* au début du projet, C = 50 avait été choisi en regardant le test. Le
protocole actuel le règle en CV sur chaque entraînement.

**G34. Intervalle de confiance et significativité ?** ✅
Bootstrap : on tire 1000 fois 450 exemples du test avec remise, on recalcule le F1, et on
prend les quantiles 2,5 % et 97,5 %. Pour comparer deux systèmes sur les mêmes exemples, le
test de McNemar compte les exemples où un seul des deux a raison.
*Preuve :* socle complet : IC [0,568 ; 0,659] ; A7 contre socle : +567 / −69, p < 10⁻⁸⁵.

**G35. Erreurs qui sont des prédictions valides ?** 🟡
Une partie des « erreurs » sont des hésitations entre relations voisines, parfois toutes deux
acceptables.
*Preuve :* sur un découpage, la bonne réponse est deuxième dans 48 des 74 erreurs de la
régression logistique ; l'exactitude passe de 0,836 à 0,942 en top-2.
*À compléter :* annoter ces 74 erreurs pour séparer les vraies ambiguïtés des vraies erreurs.

## Semaines 8 à 10 — Performance et variantes (thèmes P et V)

**G36. Stocker des millions d'arcs ?** ✅
Remplacer les chaînes par des identifiants entiers, et ranger les voisins de chaque nœud dans
un tableau compact (CSR : un tableau d'arcs et un tableau de positions de départ). Moins de
mémoire, accès direct aux voisins. Nous interrogeons l'API JDM avec un cache SQLite (1,2 Go),
ce qui évite de charger tout le graphe.

**G37. Un index inversé « symbole → règles » change-t-il le résultat ?** ✅
Non. Une règle sans aucun symbole commun avec l'entrée a un cosinus nul des deux côtés, donc
un score de 0. Elle ne peut pas battre une règle qui partage au moins un symbole. L'index évite
juste de calculer ces zéros. Il faut indexer les deux côtés (A et B).

**G38. Ce qu'on recalcule inutilement ?** ✅
Les signatures des termes (gardées en cache SQLite), les requêtes JDM (cache), la
normalisation des règles (faite une seule fois à la compilation en matrices creuses dans
[adeb/classify.py](adeb/classify.py)).

**G39. Complexité de la fusion gloutonne ?** ✅
Chaque nouvel exemple est comparé à toutes les règles actives : jusqu'à n comparaisons, donc
O(n²) dans le pire cas.
*Preuve :* pour une relation, 0,02 s avec n = 25 ; 0,06 s avec 50 ; 0,21 s avec 100 ; 0,46 s avec
154. Doubler n multiplie le temps par 3 à 3,5 : la croissance est proche du carré.

**G40. LSH ?** ✅
Le hachage sensible à la localité range les vecteurs proches dans les mêmes cases, pour ne
comparer une entrée qu'à quelques règles. Le prix : on peut rater la vraie règle la plus
proche (recherche approchée).

**G41. Étapes parallélisables ?** ✅
L'apprentissage de chaque relation, car on ne fusionne jamais deux types différents ; le calcul
des signatures de termes différents ; la classification de chaque expression.

**G42. Symbolique contre neuronal ?** ✅
Un système symbolique explique ses réponses (règle, symboles), demande peu de données et
s'entraîne vite. Un réseau neuronal capte mieux le contexte, mais demande plus de données et
explique mal. Inatteignable pour notre système : comprendre le contexte de la phrase.
*Preuve :* notre régression logistique est un intermédiaire : explicable (poids des symboles),
0,84 avec 750 exemples, 3 s d'apprentissage.

**G43. Classifieur à plongements pour une paire (A, B) ?** ✅
Concaténer les vecteurs [a ; b], ajouter la différence a − b et le produit terme à terme a ⊙ b :
ces deux derniers décrivent la relation entre les deux mots.
*Preuve (variante B9) :* plongements par random indexing de A et B, puis régression logistique
sur [a ; b] : 0,788 pour D = 512, contre 0,842 pour les signatures creuses.

**G44. LLM en few-shot ?** ✅
Variabilité : le choix des exemples, leur ordre, la formulation de la consigne, la
température. Circularité : si le même LLM a produit le corpus, il retrouve ses propres
formulations. C'est notre cas, puisque notre corpus est généré par IA.

**G45. Polysémie ?** 🟡
L'union de tous les sens d'un mot grossit sa signature et la rapproche de règles sans rapport.
*Preuve :* « charrette » contient `isa:personne`, ce qui fait classer « roue de la charrette »
en possession. *À compléter :* compter la part des erreurs due à la polysémie (G48).

**G46. 100 nouveaux exemples : lesquels ?** ✅
Ceux sur lesquels le modèle hésite le plus (petit écart entre les deux meilleures relations),
en priorité dans les paires de relations les plus confondues : possession/auteur,
lieu/origine, agent/patient.

**G47. Plongements de graphe comme signatures ?** ✅
On gagne des vecteurs denses et compacts, qui rapprochent des mots sans symbole commun. On perd
la lisibilité : une dimension de plongement ne veut rien dire, la règle n'est plus explicable.
*Preuve (B9) :* nos signatures compressées en 512 dimensions : modèle 15 fois plus petit,
5 points de F1 en moins, et plus aucune explication par symbole.

## Semaines 11 et 12 — Analyse des erreurs (thème Q)

**G48. Catégoriser les erreurs.** ⬜
À faire en groupe : classer à la main les erreurs d'un découpage en cinq catégories (base
lacunaire, polysémie, segmentation, ambiguïté légitime, mauvaise étiquette), puis comparer à
l'article §4.5.
*Point de départ :* 74 erreurs de la régression logistique sur le découpage 0 ; 48 ont la bonne
réponse en deuxième position (candidates « ambiguïté légitime ») ; aucune n'a de terme inconnu
de JDM.

**G49. « Richesse du royaume » classé en lieu ?** ✅
GRASP-it compare surtout B : « royaume » ressemble aux B de la relation lieu. Il faudrait donner
plus de poids à A, qui est abstrait (« richesse » → caractérisation), ou pondérer les symboles.
*Preuve :* `adeb.predict --grasp` donne lieu (55 %) ; la régression logistique, qui apprend un
poids par symbole, donne caractérisation (99 %).

**G50. « Restaurant de fruits de mer » ?** ✅
Deux « de » : « restaurant | fruits de mer » ou « restaurant de fruits | mer ». La bonne coupure
demande de savoir que « fruits de mer » est une unité. Notre `choose_split` la trouve, car
« fruits de mer » existe dans JDM.
*Preuve :* `adeb.predict` coupe bien et prédit thème (99 %).

**G51. Ajouter la relation A–B de la base comme trait ?** ✅
C'est dangereux parce que la relation à prédire est elle-même une relation JDM : le trait peut
contenir la réponse. Le score monte, mais on ne mesure plus la capacité à généraliser à des
paires que la base ne connaît pas.
*Preuve :* A7 + AB : 0,872 contre 0,847, gain que nous refusons ; AB est exclu de la
configuration finale.

**G52. Répondre « je ne sais pas » ou plusieurs relations ?** ✅
Quand la meilleure relation n'est pas nettement au-dessus de la deuxième. Notre programme
affiche une deuxième relation quand sa probabilité dépasse la moitié de celle de la première
(option `--ratio`), et donne toujours son top-2 pour les cas ambigus du test caché.
