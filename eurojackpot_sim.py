#!/usr/bin/env python3
"""
Eurojackpot-Simulation: Wie lange dauert es bis zum ersten Millionengewinn?

Annahmen (alle oben als Parameter anpassbar):
  * Pro Ziehung werden ZETTEL x TIPPS_PRO_ZETTEL feste Tipps gespielt (Standard 5 x 9 = 45).
  * Es wird nur gespielt, wenn der Jackpot >= 80 Mio. EUR ist. Wie oft das vorkommt,
    steckt in ANTEIL_ZIEHUNGEN_MIT_80MIO (Schaetzwert, kein offizieller Wert).
  * "Millionengewinn" wird in zwei Varianten ausgewertet:
      streng:  nur Gewinnklasse 1 (5 + 2)  -> Jackpot, immer >= 80 Mio.
      locker:  Gewinnklasse 1 oder 2 (5 + 1). Klasse 2 zahlt bei hohen Jackpots
               oft um die 1 Mio., aber nicht garantiert (optimistische Variante).

Teil 1 simuliert echte Ziehungen (Kugel fuer Kugel) und prueft, dass die Trefferquote
zur Theorie passt. Teil 2 simuliert viele "Spielerleben" bis zum ersten Treffer.
"""

from math import comb

import numpy as np

# ---------------- Parameter ----------------
ZETTEL = 5
TIPPS_PRO_ZETTEL = 9
EINSATZ_PRO_TIPP = 2.00          # EUR
GEBUEHR_PRO_ZETTEL = 0.50        # EUR, je nach Bundesland/Anbieter unterschiedlich
ZIEHUNGEN_PRO_JAHR = 104         # Dienstag + Freitag
ANTEIL_ZIEHUNGEN_MIT_80MIO = 0.30  # Schaetzung: Anteil der Ziehungen mit Jackpot >= 80 Mio.
SPIELERLEBEN = 200_000           # Anzahl simulierter Laeufe in Teil 2
TEST_ZIEHUNGEN = 2_000_000       # Kugel-fuer-Kugel-Ziehungen in Teil 1
SEED = 42
# -------------------------------------------

rng = np.random.default_rng(SEED)
TIPPS = ZETTEL * TIPPS_PRO_ZETTEL
KOMBIS = comb(50, 5) * comb(12, 2)               # 139.838.160

# Wahrscheinlichkeit pro Tipp
P_KL1 = 1 / KOMBIS                               # 5 + 2
P_KL2 = comb(2, 1) * comb(10, 1) / KOMBIS        # 5 + 1  (20 Kombinationen)


def zufalls_masken(n, gesamt, k):
    """n zufaellige k-aus-gesamt-Ziehungen als Bitmasken (int64)."""
    idx = np.argsort(rng.random((n, gesamt)), axis=1)[:, :k]
    return np.bitwise_or.reduce(np.left_shift(np.int64(1), idx.astype(np.int64)), axis=1)


def teil1_echte_ziehungen():
    tipp_haupt = zufalls_masken(TIPPS, 50, 5)
    tipp_euro = zufalls_masken(TIPPS, 12, 2)

    kl1 = kl2 = 0
    batch = 100_000
    for _ in range(TEST_ZIEHUNGEN // batch):
        z_haupt = zufalls_masken(batch, 50, 5)
        z_euro = zufalls_masken(batch, 12, 2)
        treffer_h = np.bitwise_count(z_haupt[:, None] & tipp_haupt[None, :])
        treffer_e = np.bitwise_count(z_euro[:, None] & tipp_euro[None, :])
        fuenf = treffer_h == 5
        kl1 += int(np.sum(fuenf & (treffer_e == 2)))
        kl2 += int(np.sum(fuenf & (treffer_e == 1)))

    erwartet1 = TEST_ZIEHUNGEN * TIPPS * P_KL1
    erwartet2 = TEST_ZIEHUNGEN * TIPPS * P_KL2
    print(f"Teil 1: {TEST_ZIEHUNGEN:,} echte Ziehungen gegen {TIPPS} feste Tipps".replace(",", "."))
    print(f"  5+2 Treffer: {kl1:4d}   (Theorie: {erwartet1:6.1f})")
    print(f"  5+1 Treffer: {kl2:4d}   (Theorie: {erwartet2:6.1f})")
    print()


def fmt(x):
    return f"{x:,.0f}".replace(",", ".")


def teil2_spielerleben(name, p_tipp):
    p_ziehung = 1 - (1 - p_tipp) ** TIPPS
    # Anzahl gespielter Ziehungen bis zum ersten Treffer (geometrisch verteilt,
    # mathematisch identisch zum Kugel-fuer-Kugel-Simulieren, nur schneller)
    ziehungen = rng.geometric(p_ziehung, size=SPIELERLEBEN)
    jahre = ziehungen / (ZIEHUNGEN_PRO_JAHR * ANTEIL_ZIEHUNGEN_MIT_80MIO)
    kosten = ziehungen * (TIPPS * EINSATZ_PRO_TIPP + ZETTEL * GEBUEHR_PRO_ZETTEL)

    print(f"Variante {name}: Chance pro Ziehung 1 zu {fmt(1 / p_ziehung)}")
    print(f"  {'':22s}{'Ziehungen':>14s}{'Jahre':>12s}{'Kosten EUR':>18s}")
    for label, q in [("Gluecklichste 10 %", 0.10), ("Median (50 %)", 0.50),
                     ("Durchschnitt", None), ("Pechvoegel 90 %", 0.90)]:
        f = (lambda a: a.mean()) if q is None else (lambda a, q=q: np.quantile(a, q))
        print(f"  {label:22s}{fmt(f(ziehungen)):>14s}{fmt(f(jahre)):>12s}{fmt(f(kosten)):>18s}")
    in_50_jahren = np.mean(jahre <= 50) * 100
    print(f"  Anteil, die es innerhalb von 50 Jahren schaffen: {in_50_jahren:.3f} %")
    print()


if __name__ == "__main__":
    spiele_pro_jahr = ZIEHUNGEN_PRO_JAHR * ANTEIL_ZIEHUNGEN_MIT_80MIO
    kosten_ziehung = TIPPS * EINSATZ_PRO_TIPP + ZETTEL * GEBUEHR_PRO_ZETTEL
    print(f"Setup: {ZETTEL} Zettel x {TIPPS_PRO_ZETTEL} Tipps = {TIPPS} Tipps, "
          f"{kosten_ziehung:.2f} EUR pro Ziehung, ~{spiele_pro_jahr:.0f} Ziehungen/Jahr mit Jackpot >= 80 Mio.\n")
    teil1_echte_ziehungen()
    teil2_spielerleben("streng (nur 5+2)", P_KL1)
    teil2_spielerleben("locker (5+2 oder 5+1)", P_KL1 + P_KL2)
