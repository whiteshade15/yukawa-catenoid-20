# Lower-energy configurations of Yukawa particles on catenoids

Author: Cyrus White (whiteshade15). License: CC BY 4.0.

N points on r = c cosh(z/c), |z| <= zm, c cosh(zm/c) = 1. Energy: sum over pairs of exp(-10 r)/r.

20 of the 113 catenoid entries of the Cambridge table (Kusumaatmaja and Wales, Phys. Rev. Lett. 110, 165502, 2013; table read on 2026-12-27) are lowered, by 1.2e-6 to 0.276. See `verification.txt` (energies computed in 40-digit arithmetic) and `configurations/`.

What is not claimed:
- These are not proved to be global minima.
- The search started from the published structures. It is an improvement, not an independent rediscovery.
- For N=340, c=0.525 and N=375, c=0.5, the gain comes entirely from rescaling a structure published for a neighbouring c.
- N=360, c=0.8 is a flat valley (the two boundary rings rotate at no cost), not an isolated minimum.
- No lower value was found in the literature, but 29 of the 64 citing works listed by OpenAlex could not be opened.

Check: `pip install numpy mpmath; python3 verif.py configurations cambridge.tsv` (about 90 s).

Found with AI assistance (Claude); checked by a second, separately written program (`relecture/`, output in `out.txt`; to rerun it, save the Cambridge table as `relecture/table.html` and its xyz files in `relecture/ref/`).
