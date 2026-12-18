"""Prédit la (ou les) relation(s) sémantique(s) d'une forme « A de B ».

Usage :
    python -X utf8 -m adeb.predict "désert d'Algérie" "tabouret de bois"
    python -X utf8 -m adeb.predict -i                 # mode interactif
    python -X utf8 -m adeb.predict -f phrases.txt     # une forme par ligne
Options :
    --explain   affiche les traits qui ont le plus pesé dans la décision
    --budget S  temps max accordé aux requêtes JDM pour un terme jamais vu (défaut 0.8 s)
    --ratio R   relations secondaires affichées si proba >= R x proba de la meilleure (défaut 0.5)
    --grasp     prédit avec les règles GRASP-it (socle) au lieu de la régression logistique

N'importe pas scikit-learn : le modèle léger (models/model_light.joblib) se charge
en une fraction de seconde et la prédiction elle-même prend moins d'1 ms.
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np

from .signature import SignatureBuilder, _start, block_normalize, select
from .preprocess import candidates

ROOT = Path(__file__).resolve().parent.parent
LIGHT_PATH = ROOT / "models" / "model_light.joblib"
GRASP_PATH = ROOT / "models" / "grasp.joblib"

LABELS = {
    "r_has_causatif": "Conséquence", "r_has_property-1": "Caractérisation",
    "r_objet>matière": "Matière", "r_lieu>origine": "Origine", "r_topic": "Topic",
    "r_depict": "Dépiction", "r_holo": "Holonymie (partie de)", "r_lieu": "Lieu",
    "r_processus>agent": "Agent", "r_processus>patient": "Patient",
    "r_processus>instr-1": "Instrument", "r_own-1": "Possession",
    "r_quantificateur": "Quantification", "r_social_tie": "Lien social",
    "r_product_of": "Auteur / créateur",
}


class Predictor:
    def __init__(self, path: Path = LIGHT_PATH, budget: float = 0.8, grasp: bool = False):
        m = joblib.load(path)
        self.vocab, self.coef = m["vocab"], m["coef"]
        self.intercept, self.classes = m["intercept"], np.array(m["classes"])
        self.groups = set(m["groups"])
        self.grasp = None
        if grasp:                      # règles GRASP-it (socle) : python -m adeb.train
            g = joblib.load(GRASP_PATH)
            self.grasp, self.grasp_groups = g["model"], g["groups"]
        self.sb = SignatureBuilder()
        self.budget = budget

    def _choose_split(self, phrase: str, budget: float):
        """Parmi les découpages possibles (« lunettes | soleil de marque » ou
        « lunettes de soleil | marque »), garde le premier dont A et B existent dans JDM :
        d'abord d'après le cache des signatures, sinon en interrogeant JDM en parallèle."""
        cands = candidates(phrase)
        if not cands:
            raise ValueError(f"pas de forme « A de B » dans {phrase!r}")
        if len(cands) == 1:
            return cands[0]
        known = lambda t: self.sb.cached_signature(t) is not None  # noqa: E731
        for g in cands:
            if known(g.a) and known(g.b):
                return g
        terms = {t for g in cands for t in (g.a, g.b) if not known(t)}
        jobs = {t: _start(self.sb.jdm.node, t) for t in terms}
        deadline = time.monotonic() + budget
        for job in jobs.values():
            job.join(max(0.0, deadline - time.monotonic()))
        exists = lambda t: known(t) or (not jobs[t].is_alive() and jobs[t].result is not None)  # noqa: E731
        return next((g for g in cands if exists(g.a) and exists(g.b)), cands[0])

    def predict(self, phrase: str, ratio: float = 0.5, explain: int = 0, model: str = "a7") -> dict:
        t0 = time.perf_counter()
        g = self._choose_split(phrase, self.budget / 3)
        feats, missing = self.sb.features_within(g, self.budget - (time.perf_counter() - t0))
        if model == "grasp":
            c = self.grasp.classify(select(feats, self.grasp_groups), explain=bool(explain))
            top3 = c["ranking"][:3]
            out = {"phrase": phrase, "A": g.a, "B": g.b, "det": g.det, "relations": top3[:1],
                   "top3": top3, "missing": missing, "ms": 1000 * (time.perf_counter() - t0),
                   "rule": c.get("rule")}
            if explain:
                out["why"] = [(w, f"A|{k}") for k, w in c["symbols_A"]] + [(w, f"B|{k}") for k, w in c["symbols_B"]]
            return out
        x = block_normalize(select(feats, self.groups))
        idx = [(self.vocab[k], v) for k, v in x.items() if k in self.vocab]
        z = self.intercept.copy()
        for j, v in idx:
            z += self.coef[:, j] * v
        p = np.exp(z - z.max())
        p /= p.sum()
        order = np.argsort(-p)
        best = p[order[0]]
        rels = [(self.classes[i], float(p[i])) for i in order[:3] if p[i] >= ratio * best]
        out = {"phrase": phrase, "A": g.a, "B": g.b, "det": g.det, "relations": rels,
               "top3": [(self.classes[i], float(p[i])) for i in order[:3]],
               "missing": missing, "ms": 1000 * (time.perf_counter() - t0)}
        if explain:
            c = order[0]
            inv = {j: k for k, j in self.vocab.items()} if not hasattr(self, "_inv") else self._inv
            self._inv = inv
            contrib = sorted(((self.coef[c, j] * v, inv[j]) for j, v in idx), reverse=True)
            out["why"] = contrib[:explain]
        return out


def show(r: dict):
    unit = "score " if r.get("rule") else ""
    rels = " OU ".join(f"{rel} ({LABELS[rel]}, {unit}{p:.0%})" for rel, p in r["relations"])
    print(f"{r['phrase']}  =>  {rels}")
    others = ", ".join(f"{rel} {p:.0%}" for rel, p in r["top3"] if rel not in dict(r["relations"]))
    det = f", det={r['det']}" if r["det"] else ""
    print(f"    A={r['A']!r} B={r['B']!r}{det} | autres : {others or '-'} | {r['ms']:.0f} ms")
    if r.get("rule"):
        ru = r["rule"]
        print(f"    règle n° {ru['index']} : {ru['examples']} exemple(s) fusionné(s), w = {ru['w']}")
    if r["missing"]:
        print(f"    (requêtes JDM non abouties dans le budget : {', '.join(r['missing'])})")
    for w, feat in r.get("why", []):
        print(f"      {w:+.2f}  {feat}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phrases", nargs="*")
    ap.add_argument("-i", "--interactive", action="store_true")
    ap.add_argument("-f", "--file", type=Path)
    ap.add_argument("--explain", type=int, nargs="?", const=6, default=0)
    ap.add_argument("--budget", type=float, default=0.8)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--grasp", action="store_true")
    args = ap.parse_args()
    model = "grasp" if args.grasp else "a7"

    t0 = time.perf_counter()
    pred = Predictor(budget=args.budget, grasp=args.grasp)
    print(f"(modèle chargé en {1000 * (time.perf_counter() - t0):.0f} ms)")

    phrases = list(args.phrases)
    if args.file:
        phrases += [l.strip() for l in args.file.read_text(encoding="utf-8").splitlines() if l.strip()]
    for ph in phrases:
        show(pred.predict(ph, args.ratio, args.explain, model))
    if args.interactive or not phrases:
        print("Tapez une forme « A de B » (ligne vide pour quitter).")
        while True:
            try:
                ph = input("> ").strip()
            except EOFError:
                break
            if not ph:
                break
            try:
                show(pred.predict(ph, args.ratio, args.explain, model))
            except ValueError as e:
                print(f"    {e}")


if __name__ == "__main__":
    main()
