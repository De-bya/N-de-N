"""Variante A1 : fusion agglomérative hiérarchique, un arbre binaire par type (04_variantes).

Le socle fusionne de façon gloutonne, dans l'ordre du corpus : le résultat dépend de cet
ordre (question de fond n° 2). Ici on fusionne toujours LE MEILLEUR COUPLE d'abord :

    feuilles <- une règle <s(A), s(B)> par exemple (signatures de norme 1)
    tant qu'il reste plus d'un nœud :
        (a, b) <- les deux nœuds dont la similarité est la plus haute
        p <- nœud(L = a.L + b.L, R = a.R + b.R, enfants = [a, b])
        retirer a et b, ajouter p
    la racine est le prototype du type

Chaque fusion crée un nœud à deux enfants : c'est un ARBRE BINAIRE. Avec n exemples, il y
a exactement n - 1 fusions, donc 2n - 1 nœuds (n feuilles + n - 1 nœuds internes).
Aucun seuil à régler, et le résultat ne dépend pas de l'ordre des exemples (aux ex æquo
près). La fusion reste celle du socle : somme des vecteurs (lien « centroïde »).

[Choix] Similarité entre deux nœuds (linkage) :
    "mean"  moyenne des cosinus gauche et droit (la formule de classification)
    "min"   le plus petit des deux (A ET B doivent se ressembler)

[Choix] Classification (mode), avec score(nœud) = ½ (cos(s(A), L) + cos(s(B), R)) :
    "root"     seulement les racines : un prototype par type (comme Trim quand tout fusionne)
    "descent"  on part de la racine et on descend vers l'enfant le plus proche tant que
               son score est meilleur ; le score du type est celui du nœud d'arrêt
    "all"      le meilleur de tous les nœuds de l'arbre (comme No Trim)

Astuce de calcul : le cosinus entre deux nœuds ne dépend que des produits scalaires
entre leurs feuilles. On calcule une fois la matrice de Gram G = F·Fᵀ des feuilles
(n × n, petite), puis, pour deux groupes de feuilles I et J :
    dot(I, J) = Σ_{i∈I, j∈J} G[i, j]     et     cos(I, J) = dot(I, J) / √(dot(I, I)·dot(J, J))
Une fusion ne demande donc qu'une addition de lignes : O(n) par fusion, O(n³) en tout.
"""
import numpy as np
from scipy import sparse

from .classify import _Index, split_ab
from .learn import unit
from .similarity import contributions, cosine


def agglomerate(GL: np.ndarray, GR: np.ndarray, linkage: str = "mean"):
    """Fusion agglomérative sur les matrices de Gram gauche et droite des feuilles.

    Renvoie (children, members) : children[k] = (a, b) pour un nœud interne, None pour
    une feuille ; members[k] = indices des feuilles couvertes. Les nœuds 0..n-1 sont les
    feuilles ; chaque fusion ajoute un nœud ; le dernier est la racine."""
    n = len(GL)
    children: list = [None] * n
    members: list = [(i,) for i in range(n)]
    if n == 1:
        return children, members
    DL, DR = GL.astype(float).copy(), GR.astype(float).copy()   # dot(nœud i, nœud j)
    active = list(range(n))                                      # nœuds encore « libres »
    node_of = list(range(n))                                     # ligne de D -> nœud
    for _ in range(n - 1):
        sl, sr = np.diag(DL), np.diag(DR)
        cl = DL / np.sqrt(np.outer(sl, sl) + 1e-12)
        cr = DR / np.sqrt(np.outer(sr, sr) + 1e-12)
        sim = (cl + cr) / 2 if linkage == "mean" else np.minimum(cl, cr)
        idx = np.array(active)
        sub = sim[np.ix_(idx, idx)]
        np.fill_diagonal(sub, -np.inf)
        i, j = np.unravel_index(int(np.argmax(sub)), sub.shape)   # ex æquo : premier trouvé
        a, b = int(idx[i]), int(idx[j])
        # le nouveau nœud prend la ligne de a : ses produits scalaires sont les sommes
        for D in (DL, DR):
            D[a, :] += D[b, :]
            D[:, a] += D[:, b]          # D[a, a] vaut maintenant aa + 2ab + bb
        new = len(children)
        children.append((node_of[a], node_of[b]))
        members.append(tuple(sorted(members[node_of[a]] + members[node_of[b]])))
        node_of[a] = new
        active.remove(b)
    return children, members


class GraspTree:
    """GRASP-it avec un arbre binaire par type, appris par fusion agglomérative."""

    def __init__(self, linkage: str = "mean", mode: str = "descent"):
        self.linkage, self.mode = linkage, mode

    def fit(self, X: list[dict], y: list[str]) -> "GraspTree":
        pairs = [tuple(unit(s) for s in split_ab(f)) for f in X]
        self.classes_ = np.array(sorted(set(y)))
        self._ia = _Index(a for a, _ in pairs)
        self._ib = _Index(b for _, b in pairs)
        FA, FB = self._ia.matrix([a for a, _ in pairs]), self._ib.matrix([b for _, b in pairs])
        self.nodes = []        # (type, enfants (indices globaux) ou None, exemples couverts)
        self.roots = {}
        rowsL, rowsR = [], []
        for c in self.classes_:
            idx = [i for i, t in enumerate(y) if t == c]
            fa, fb = FA[idx], FB[idx]
            children, members = agglomerate((fa @ fa.T).toarray(), (fb @ fb.T).toarray(), self.linkage)
            base = len(self.nodes)
            for ch, mem in zip(children, members):
                kids = None if ch is None else (base + ch[0], base + ch[1])
                self.nodes.append((c, kids, tuple(idx[m] for m in mem)))
                ind = sparse.csr_matrix((np.ones(len(mem)), (np.zeros(len(mem), int), mem)),
                                        shape=(1, len(idx)))
                rowsL.append(ind @ fa)        # somme des feuilles = vecteur du nœud
                rowsR.append(ind @ fb)
            self.roots[c] = len(self.nodes) - 1
        self._NL = self._unit_rows(sparse.vstack(rowsL).tocsr())
        self._NR = self._unit_rows(sparse.vstack(rowsR).tocsr())
        self._types = np.array([n[0] for n in self.nodes])
        return self

    @staticmethod
    def _unit_rows(M):
        n = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
        n[n == 0] = 1.0
        return sparse.diags(1.0 / n) @ M

    @property
    def n_rules(self) -> int:
        return len(self.nodes)

    @property
    def depth(self) -> dict:
        """Profondeur de chaque arbre (nombre d'arêtes de la racine à la feuille la plus basse)."""
        def d(k):
            kids = self.nodes[k][1]
            return 0 if kids is None else 1 + max(d(kids[0]), d(kids[1]))
        return {c: d(r) for c, r in self.roots.items()}

    def node_scores(self, X: list[dict]) -> np.ndarray:
        pairs = [split_ab(f) for f in X]
        A = self._ia.matrix([a for a, _ in pairs])
        B = self._ib.matrix([b for _, b in pairs])
        return 0.5 * ((A @ self._NL.T).toarray() + (B @ self._NR.T).toarray())

    def descend(self, s: np.ndarray, root: int) -> list[int]:
        """Chemin de descente : vers l'enfant le plus proche, tant qu'il fait mieux."""
        path = [root]
        while (kids := self.nodes[path[-1]][1]) is not None:
            best = max(kids, key=lambda k: s[k])
            if s[best] <= s[path[-1]]:
                break
            path.append(best)
        return path

    def scores(self, X: list[dict]) -> np.ndarray:
        S = self.node_scores(X)
        out = np.zeros((len(X), len(self.classes_)))
        for j, c in enumerate(self.classes_):
            r = self.roots[c]
            if self.mode == "root":
                out[:, j] = S[:, r]
            elif self.mode == "all":
                out[:, j] = S[:, self._types == c].max(axis=1)
            else:
                out[:, j] = [s[self.descend(s, r)[-1]] for s in S]
        return out

    def predict(self, X: list[dict]) -> np.ndarray:
        return self.classes_[self.scores(X).argmax(axis=1)]

    def classify(self, features: dict, top: int = 4) -> dict:
        """Type prédit, chemin de descente dans son arbre et symboles décisifs."""
        s = self.node_scores([features])[0]
        sc = self.scores([features])[0]
        c = self.classes_[int(sc.argmax())]
        path = self.descend(s, self.roots[c])
        k = path[-1]
        a, b = split_ab(features)
        L = dict(zip(self._ia.vocab, self._NL[k].toarray().ravel()))
        R = dict(zip(self._ib.vocab, self._NR[k].toarray().ravel()))
        L, R = {x: w for x, w in L.items() if w}, {x: w for x, w in R.items() if w}
        return {"type": c, "ranking": sorted(zip(self.classes_, sc), key=lambda t: -t[1]),
                "path": [(n, float(s[n]), len(self.nodes[n][2])) for n in path],
                "cos_A": cosine(a, L), "cos_B": cosine(b, R),
                "symbols_A": [(x, v) for v, x in contributions(a, L)[:top]],
                "symbols_B": [(x, v) for v, x in contributions(b, R)[:top]]}
