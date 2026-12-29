# Lower-energy configurations of Yukawa particles on catenoids

Author: Cyrus White (whiteshade15). License: CC BY 4.0.

N points on r = c cosh(z/c), |z| <= zm, c cosh(zm/c) = 1. Energy: sum over pairs of exp(-10 r)/r.

21 of the 113 catenoid entries of the Cambridge table (Kusumaatmaja and Wales, Phys. Rev. Lett. 110, 165502, 2013; table read on 2026-12-27 and unchanged on 2026-12-28) are lowered, by 1.2e-6 to 0.276. See `verification.txt` (energies computed in 40-digit arithmetic) and `configurations/`.

Update of 2026-12-29 (longer search, 300 s per case, on the 32 cases with N >= 450):

| N | c | Cambridge table | first release (2026-12-27) | now |
|---|---|---|---|---|
| 500 | 0.7 | 3797.3088467369 | 3797.2728681821 | 3797.2285854363 |
| 550 | 0.525 | 4600.1780500792 | not listed | 4600.1656470987 |
| 550 | 0.7 | 4824.9876536970 | 4824.9873141799 | 4824.9815974374 |
| 600 | 0.525 | 5718.1547773799 | 5718.1275129101 | 5718.1057687057 |

The three replaced configurations are kept in `history/2026-12-27/`. The repository name still says 20; there are now 21 cases.

What is not claimed:
- These are not proved to be global minima. Three first-release values were lowered again within minutes of extra search, so even lower values are plausible for N >= 450.
- The four updated configurations differ from the published ones by local rearrangements of a few particles, not by a new overall structure.
- The search started from the published structures. It is an improvement, not an independent rediscovery.
- For N=340, c=0.525 and N=375, c=0.5, the gain comes entirely from rescaling a structure published for a neighbouring c.
- N=360, c=0.8 is a flat valley (the two boundary rings rotate at no cost), not an isolated minimum.
- No lower value was found in the literature, but 29 of the 64 citing works listed by OpenAlex could not be opened.

Check: `pip install numpy mpmath; python3 verif.py configurations cambridge.tsv` (about 90 s).

Found with AI assistance (Claude); checked by a second, separately written program (`relecture/`; for the 2026-12-29 update, `relecture/pass3_review.py` and its output, whose paths are those of our working folder).
