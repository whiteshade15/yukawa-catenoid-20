#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Relecture adverse independante -- passe 3, catenoide r = c cosh(z/c), |z| <= zm,
c cosh(zm/c) = 1, energie = somme_{i<j} exp(-10 d)/d.

Code ecrit de zero (aucun script du dossier n'a ete lu ni utilise).
Donnees lues : candidats/*.xyz, cambridge_xyz/*.xyz, table_cambridge_2026-12-28.html,
configurations/{500_0.7,550_0.7,600_0.525}.xyz.

Usage : python3 relecture.py [budget_secondes_test5_par_depart]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, re, time
import numpy as np
import mpmath as mp
from scipy.optimize import minimize
from scipy.spatial import Delaunay
from multiprocessing import Pool

mp.mp.dps = 40

BASE = "/mnt/project-files/charges-catenoide/"
P3 = BASE + "passe3/"
TABLE = P3 + "table_cambridge_2026-12-28.html"

CASES = [
    dict(tag="A1", N=500, c="0.7", cand="500_0.7.xyz", cam="0.70.500.xyz", old="500_0.7.xyz",
         E="3797.2285854363", T="3797.3088467369", dT="0.080261", dO="0.044283"),
    dict(tag="A2", N=550, c="0.525", cand="550_0.525.xyz", cam="0.525.550.xyz", old=None,
         E="4600.1656470987", T="4600.1780500792", dT="0.012403", dO=None),
    dict(tag="A3", N=550, c="0.7", cand="550_0.7.xyz", cam="0.70.550.xyz", old="550_0.7.xyz",
         E="4824.9815974374", T="4824.9876536970", dT="0.006056", dO="0.005717"),
    dict(tag="A4", N=600, c="0.525", cand="600_0.525.xyz", cam="0.525.600.xyz", old="600_0.525.xyz",
         E="5718.1057687057", T="5718.1547773799", dT="0.049009", dO="0.021744"),
]


def P(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------
# lecture des fichiers
# ----------------------------------------------------------------------------
def read_xyz(path):
    """Renvoie (N annonce, commentaire, liste de triplets de CHAINES)."""
    with open(path) as f:
        lines = f.read().split("\n")
    n = int(lines[0].split()[0])
    com = lines[1].strip()
    pts = []
    for ln in lines[2:]:
        t = ln.split()
        if not t:
            continue
        assert len(t) == 4, ("ligne inattendue", ln)
        pts.append((t[1], t[2], t[3]))
    return n, com, pts


def parse_table(path):
    s = open(path, errors="replace").read()
    # la page contient deux tables (catenoides puis onduloides) : on ne lit que la premiere
    i0 = s.index("<TABLE"); i1 = s.index("</TABLE>", i0)
    cat = s[i0:i1]
    assert "Catenoid Waist Radius" in cat[:600] and "Unduloid" not in cat
    rows = re.findall(
        r'<TR><TD ALIGN="CENTER">\s*(\d+)\s*</TD>\s*<TD ALIGN="CENTER">\s*([0-9.]+)\s*</TD>\s*'
        r'<TD ALIGN="CENTER">\s*([0-9.]+)\s*</TD>.*?HREF="xyz/([^"]+)"', cat, flags=re.S)
    return s, rows


# ----------------------------------------------------------------------------
# haute precision (mpmath, 40 chiffres)
# ----------------------------------------------------------------------------
def energy_mp_pts(pts):
    n = len(pts)
    s = mp.mpf(0)
    m10 = mp.mpf(-10)
    for i in range(n):
        xi, yi, zi = pts[i]
        for j in range(i + 1, n):
            xj, yj, zj = pts[j]
            dx = xi - xj; dy = yi - yj; dz = zi - zj
            d = mp.sqrt(dx * dx + dy * dy + dz * dz)
            s += mp.exp(m10 * d) / d
    return s


def mp_job(args):
    """Energie brute (coordonnees du fichier telles quelles) et energie
    'certifiee' (theta = atan2(y,x), z tronque a [-zm, zm], r recalcule = c cosh(z/c))."""
    path, cstr = args
    mp.mp.dps = 40
    n, com, spts = read_xyz(path)
    c = mp.mpf(cstr)
    zm = c * mp.acosh(1 / c)
    pts = [(mp.mpf(a), mp.mpf(b), mp.mpf(d)) for a, b, d in spts]
    res_surf = mp.mpf(0); exc_z = mp.mpf("-1"); rmax = mp.mpf(0)
    proj = []
    for x, y, z in pts:
        r = mp.sqrt(x * x + y * y)
        res_surf = max(res_surf, abs(r - c * mp.cosh(z / c)))
        exc_z = max(exc_z, abs(z) - zm)
        rmax = max(rmax, r)
        th = mp.atan2(y, x)
        zc = min(max(z, -zm), zm)
        rc = c * mp.cosh(zc / c)
        proj.append((rc * mp.cos(th), rc * mp.sin(th), zc))
    e_raw = energy_mp_pts(pts)
    e_prj = energy_mp_pts(proj)
    return dict(path=path, n_decl=n, n=len(pts), com=com, zm=mp.nstr(zm, 25),
                res_surf=float(res_surf), exc_z=float(exc_z), rmax_m1=float(rmax - 1),
                e_raw=mp.nstr(e_raw, 32), e_prj=mp.nstr(e_prj, 32))


# ----------------------------------------------------------------------------
# double precision : energie, gradient, hessien en coordonnees q = (theta, z)
# ----------------------------------------------------------------------------
def embed(q, c):
    n = q.size // 2
    th = q[:n]; z = q[n:]
    r = c * np.cosh(z / c)
    return np.stack([r * np.cos(th), r * np.sin(th), z], axis=1)


_WS = {}


def EG(q, c):
    """Energie et gradient en (theta, z) ; differences explicites (pas de matrice de Gram),
    tampons N x N reutilises."""
    n = q.size // 2
    ws = _WS.get(n)
    if ws is None:
        ws = _WS[n] = [np.empty((n, n)) for _ in range(6)]
    dx, dy, dz, d, e, w = ws
    th = q[:n]; z = q[n:]
    ch = np.cosh(z / c); sh = np.sinh(z / c)
    r = c * ch
    ct = np.cos(th); st = np.sin(th)
    x = r * ct; y = r * st
    np.subtract.outer(x, x, out=dx)
    np.subtract.outer(y, y, out=dy)
    np.subtract.outer(z, z, out=dz)
    np.multiply(dx, dx, out=d)
    np.multiply(dy, dy, out=w); d += w
    np.multiply(dz, dz, out=w); d += w
    d.flat[::n + 1] = 1.0
    np.sqrt(d, out=d)
    np.multiply(d, -10.0, out=e); np.exp(e, out=e); e /= d
    e.flat[::n + 1] = 0.0
    E = 0.5 * e.sum()
    np.divide(1.0, d, out=w); w += 10.0; w *= e; w /= d      # w = -V'(d)/d
    gx = -np.einsum("ij,ij->i", w, dx)
    gy = -np.einsum("ij,ij->i", w, dy)
    gz = -np.einsum("ij,ij->i", w, dz)
    gth = -y * gx + x * gy
    gzz = sh * ct * gx + sh * st * gy + gz
    return E, np.concatenate([gth, gzz])


def tangent_report(q, c, zm, tol_act=1e-12):
    """Gradient tangent en unites de longueur d'arc + conditions KKT au bord."""
    n = q.size // 2
    z = q[n:]
    E, g = EG(q, c)
    r = c * np.cosh(z / c)
    gt = g[:n] / r                       # composante le long du parallele
    gm = g[n:] / np.cosh(z / c)          # composante le long du meridien (sens z croissant)
    top = z >= zm - tol_act
    bot = z <= -zm + tol_act
    free = ~(top | bot)
    viol = np.zeros(n)
    viol[free] = np.abs(gm[free])
    viol[top] = np.maximum(0.0, gm[top])     # E diminue vers l'interieur (z decroissant) si gm > 0
    viol[bot] = np.maximum(0.0, -gm[bot])
    mult = np.concatenate([-gm[top], gm[bot]])   # multiplicateurs (>= 0 attendu)
    return dict(E=E, gt_max=float(np.abs(gt).max()), gm_free_max=float(viol[free].max() if free.any() else 0.0),
                viol_bord_max=float(max(viol[top].max() if top.any() else 0, viol[bot].max() if bot.any() else 0)),
                ntop=int(top.sum()), nbot=int(bot.sum()),
                mult_min=float(mult.min()) if mult.size else float("nan"),
                mult_max=float(mult.max()) if mult.size else float("nan"),
                mult_sum=float(mult.sum()) if mult.size else 0.0,
                top=top, bot=bot, gm=gm)


def hessian_q(q, c):
    """Hessien analytique 2N x 2N en coordonnees (theta, z)."""
    n = q.size // 2
    th = q[:n]; z = q[n:]
    ch = np.cosh(z / c); sh = np.sinh(z / c)
    r = c * ch
    ct = np.cos(th); st = np.sin(th)
    X = np.stack([r * ct, r * st, z], 1)
    D = X[:, None, :] - X[None, :, :]
    d2 = (D * D).sum(2)
    np.fill_diagonal(d2, 1.0)
    d = np.sqrt(d2)
    U = D / d[:, :, None]
    ex = np.exp(-10.0 * d)
    V1 = -ex * (10.0 / d + 1.0 / d2)
    V2 = ex * (100.0 / d + 20.0 / d2 + 2.0 / (d2 * d))
    np.fill_diagonal(V1, 0.0); np.fill_diagonal(V2, 0.0)
    b = V1 / d
    amb = V2 - b
    G = (V1[:, :, None] * U).sum(1)                 # gradient cartesien (n,3)
    Jt = np.stack([-X[:, 1], X[:, 0], np.zeros(n)], 1)
    Jz = np.stack([sh * ct, sh * st, np.ones(n)], 1)
    J = [Jt, Jz]
    A = [np.einsum("ik,ijk->ij", Jt, U), np.einsum("ik,ijk->ij", Jz, U)]
    # derivees secondes du plongement
    d2tt = np.stack([-X[:, 0], -X[:, 1], np.zeros(n)], 1)
    d2tz = np.stack([-sh * st, sh * ct, np.zeros(n)], 1)
    d2zz = np.stack([ch / c * ct, ch / c * st, np.zeros(n)], 1)
    D2 = {(0, 0): d2tt, (0, 1): d2tz, (1, 0): d2tz, (1, 1): d2zz}
    H = np.zeros((2 * n, 2 * n))
    for a in (0, 1):
        for bb in (0, 1):
            off = amb * A[a] * A[bb].T - b * (J[a] @ J[bb].T)
            np.fill_diagonal(off, 0.0)
            diag = (amb * A[a] * A[bb]).sum(1) + b.sum(1) * (J[a] * J[bb]).sum(1) + (G * D2[(a, bb)]).sum(1)
            blk = off + np.diag(diag)
            H[a * n:(a + 1) * n, bb * n:(bb + 1) * n] = blk
    return H


def hessian_report(q, c, zm, rep):
    n = q.size // 2
    z = q[n:]
    H = hessian_q(q, c)
    # controle du hessien analytique par differences finies du gradient
    rng = np.random.default_rng(1)
    errs = []
    for _ in range(3):
        v = rng.standard_normal(2 * n)
        h = 1e-6
        fd = (EG(q + h * v, c)[1] - EG(q - h * v, c)[1]) / (2 * h)
        errs.append(np.abs(H @ v - fd).max() / np.abs(fd).max())
    sym = np.abs(H - H.T).max()
    S = np.concatenate([1.0 / (c * np.cosh(z / c)), 1.0 / np.cosh(z / c)])
    Hs = (H * S[:, None]) * S[None, :]
    Hs = 0.5 * (Hs + Hs.T)
    # variables fixees : z des points du bord a multiplicateur strictement positif
    gm = rep["gm"]
    act = (rep["top"] & (-gm > 1e-7)) | (rep["bot"] & (gm > 1e-7))
    weak = (rep["top"] | rep["bot"]) & ~act
    keep = np.concatenate([np.ones(n, bool), ~act])
    Hr = Hs[np.ix_(keep, keep)]
    ev = np.linalg.eigvalsh(Hr)
    return dict(fd_err=max(errs), sym=float(sym), n_fix=int(act.sum()), n_weak=int(weak.sum()),
                dim=int(keep.sum()), ev_low=ev[:5], ev_max=float(ev[-1]))


# ----------------------------------------------------------------------------
# minimiseur independant : L-BFGS-B en (theta, z) avec bornes sur z
# ----------------------------------------------------------------------------
def relax(q0, c, zm, maxiter=40000, gtol=2e-9, passes=3):
    n = q0.size // 2
    q0 = q0.copy()
    q0[n:] = np.clip(q0[n:], -zm, zm)
    bounds = [(None, None)] * n + [(-zm, zm)] * n
    nfev = 0
    q = q0
    for _ in range(passes):   # relances : L-BFGS-B s'arrete parfois sur la recherche lineaire
        res = minimize(EG, q, args=(c,), jac=True, method="L-BFGS-B", bounds=bounds,
                       options=dict(maxiter=maxiter, maxfun=2 * maxiter, ftol=0.0, gtol=gtol, maxcor=30))
        q = res.x; nfev += res.nfev
        rep = tangent_report(q, c, zm)
        if max(rep["gt_max"], rep["gm_free_max"], rep["viol_bord_max"]) < 5e-8:
            break
    return q, res.fun, nfev


def to_q(pts_str, c, zm):
    X = np.array([[float(a), float(b), float(d)] for a, b, d in pts_str])
    th = np.arctan2(X[:, 1], X[:, 0])
    z = np.clip(X[:, 2], -zm, zm)
    return np.concatenate([th, z]), X


def kick(q, c, zm, sigma_arc, rng, local_radius=None):
    """Secousse gaussienne (en longueur d'arc). Si local_radius est donne, seuls les points
    a moins de local_radius (distance 3D) d'un point tire au hasard sont deplaces."""
    n = q.size // 2
    z = q[n:]
    mask = np.ones(n)
    if local_radius is not None:
        X = embed(q, c)
        k = rng.integers(n)
        mask = (np.sqrt(((X - X[k]) ** 2).sum(1)) < local_radius).astype(float)
    q2 = q.copy()
    q2[:n] += mask * sigma_arc * rng.standard_normal(n) / (c * np.cosh(z / c))
    q2[n:] = np.clip(z + mask * sigma_arc * rng.standard_normal(n) / np.cosh(z / c), -zm, zm)
    return q2


def retouche_job(args):
    """Test adverse : relaxation simple, secousses independantes, puis chaine
    monotone de secousses (basin-hopping glouton), dans un budget de temps."""
    label, path, cstr, e_cand, budget, seed = args
    t0 = time.time()
    c = float(cstr)
    zm = c * np.arccosh(1.0 / c)
    n, com, spts = read_xyz(path)
    q0, X = to_q(spts, c, zm)
    N = len(spts)
    area = 2 * np.pi * c * (zm + 0.5 * c * np.sinh(2 * zm / c))   # aire du catenoide tronque
    a = np.sqrt(area / N)                                         # espacement typique
    out = [f"[{label}] depart {path.replace(BASE, '')}  N={N} c={cstr} a={a:.4f}  E_candidat={e_cand:.10f}"]
    E_start = EG(q0, c)[0]
    q, E0, nf = relax(q0, c, zm)
    out.append(f"[{label}]   E(fichier)={E_start:.10f}  relaxation simple -> E={E0:.10f} (nfev={nf})  "
               f"E-E_cand={E0 - e_cand:+.3e}")
    rng = np.random.default_rng(seed)
    best_q, best_E = q, E0
    nrel = 0
    # (a) secousses independantes depuis le minimum relaxe
    for sig in (0.02, 0.05, 0.08, 0.12):
        Es = []
        for k in range(2):
            if time.time() - t0 > 0.35 * budget:
                break
            qk, Ek, _ = relax(kick(q, c, zm, sig * a, rng), c, zm)
            nrel += 1
            Es.append(Ek)
            if Ek < best_E - 1e-10:
                best_q, best_E = qk, Ek
        if Es:
            out.append(f"[{label}]   secousses independantes sigma={sig:.2f}a : "
                       + ", ".join(f"{e - E0:+.2e}" for e in Es) + "  (E - E_relaxe)")
    # (b) chaine gloutonne
    nacc = 0; nch = 0
    # alternance : secousses globales faibles et secousses locales fortes (rayon 2.5a ou 4a)
    moves = ((0.08, None), (0.35, 2.5), (0.12, None), (0.50, 2.5), (0.30, 4.0), (0.15, None))
    stats = {}
    while time.time() - t0 < budget:
        sig, rad = moves[nch % len(moves)]
        qk, Ek, _ = relax(kick(best_q, c, zm, sig * a, rng, None if rad is None else rad * a), c, zm,
                          gtol=1e-6, passes=1)
        if Ek < best_E + 1e-5:
            qk, Ek, _ = relax(qk, c, zm)          # polissage
        st = stats.setdefault((sig, rad), [0, 0, 0])   # essais, retours au meme minimum, acceptes
        st[0] += 1
        if abs(Ek - best_E) < 1e-8:
            st[1] += 1
        nch += 1; nrel += 1
        if Ek < best_E - 1e-10:
            best_q, best_E = qk, Ek; nacc += 1; st[2] += 1
    out.append(f"[{label}]   detail (sigma/a, rayon/a): essais/retours/acceptes : "
               + " ; ".join(f"({k[0]},{k[1]}): {v[0]}/{v[1]}/{v[2]}" for k, v in stats.items()))
    out.append(f"[{label}]   chaine gloutonne : {nch} essais, {nacc} acceptes ; {nrel} relaxations en tout, "
               f"{time.time() - t0:.0f} s")
    out.append(f"[{label}]   MEILLEUR atteint = {best_E:.10f} ; gain depuis depart relaxe = {E0 - best_E:.6f} ; "
               f"meilleur - candidat = {best_E - e_cand:+.6f}  => "
               + ("CANDIDAT ATTEINT OU BATTU" if best_E <= e_cand + 1e-8 else "candidat NON atteint"))
    return label, "\n".join(out), best_E, E0


# ----------------------------------------------------------------------------
# empreintes structurelles
# ----------------------------------------------------------------------------
def pair_dists_sorted(X):
    D = X[:, None, :] - X[None, :, :]
    d = np.sqrt((D * D).sum(2))
    iu = np.triu_indices(len(X), 1)
    return np.sort(d[iu])


def degree_hist(q, c, zm):
    """Coordinences par Delaunay dans le plan conforme (c*theta, z), periodique en theta
    (approximation : metrique conforme ds^2 = cosh^2(z/c)(c^2 dtheta^2 + dz^2))."""
    n = q.size // 2
    th = np.mod(q[:n], 2 * np.pi); z = q[n:]
    L = 2 * np.pi * c
    pts = np.concatenate([np.stack([c * th + k * L, z], 1) for k in (-1, 0, 1)])
    tri = Delaunay(pts)
    nb = [set() for _ in range(n)]
    for s in tri.simplices:
        for i in range(3):
            a_, b_ = s[i], s[(i + 1) % 3]
            if n <= a_ < 2 * n:
                nb[a_ - n].add(b_ % n)
            if n <= b_ < 2 * n:
                nb[b_ - n].add(a_ % n)
    deg = np.array([len(s) for s in nb])
    edge = np.abs(z) >= zm - 1e-9
    hi = {}
    for k in np.unique(deg[~edge]):
        hi[int(k)] = int((deg[~edge] == k).sum())
    he = {}
    for k in np.unique(deg[edge]):
        he[int(k)] = int((deg[edge] == k).sum())
    return hi, he


def match_fraction(qa, qb, c, a_sp):
    """Meilleur appariement de la configuration b sur a sous les isometries du catenoide tronque
    (rotation d'axe z, z -> -z, theta -> -theta) : fraction de points de a ayant un point de b
    a moins de 0.25 a_sp, et deplacement median."""
    from scipy.spatial import cKDTree
    n = qa.size // 2
    Xa = embed(qa, c)
    tree = cKDTree(Xa)
    best = (-1, None, None)
    for sz in (1, -1):
        for st in (1, -1):
            thb = st * qb[:n]; zb = sz * qb[n:]
            rb = c * np.cosh(zb / c)
            def score(phi):
                Xb = np.stack([rb * np.cos(thb + phi), rb * np.sin(thb + phi), zb], 1)
                dd, _ = tree.query(Xb)
                return (dd < 0.25 * a_sp).mean(), np.median(dd), (dd > 0.5 * a_sp).sum()
            phis = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
            sc = [score(p)[0] for p in phis]
            k = int(np.argmax(sc))
            for p in np.linspace(phis[k] - 2 * np.pi / 1440, phis[k] + 2 * np.pi / 1440, 81):
                f, med, far = score(p)
                if f > best[0]:
                    best = (f, med, int(far))
    return best


def struct_compare(qa, qb, c):
    n = qa.size // 2
    Xa = embed(qa, c); Xb = embed(qb, c)
    da = pair_dists_sorted(Xa); db = pair_dists_sorted(Xb)
    za = np.sort(qa[n:]); zb = np.sort(qb[n:]); zbf = np.sort(-qb[n:])
    dz = min(np.abs(za - zb).max(), np.abs(za - zbf).max())
    return float(np.abs(da - db).max()), float(np.sqrt(((da - db) ** 2).mean())), float(dz)


# ----------------------------------------------------------------------------
def main():
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 200.0
    T0 = time.time()
    P("=" * 100)
    P("RELECTURE ADVERSE INDEPENDANTE -- passe 3 -- ", time.strftime("%Y-%m-%d %H:%M:%S"))
    P("numpy", np.__version__, "| mpmath", mp.__version__, "| dps =", mp.mp.dps, "| backend", mp.libmp.BACKEND)
    P("=" * 100)

    # ---------------- controle 1 : table ----------------
    html, rows = parse_table(TABLE)
    P(f"\n[1] TABLE : {len(rows)} lignes lues dans {TABLE.replace(BASE, '')} ; nombre de <TABLE> : "
      f"{len(re.findall('<TABLE', html, flags=re.I))} (catenoides, onduloides ; seule la premiere est lue)")
    tab = {}
    dup = 0
    for N_, c_, E_, f_ in rows:
        key = (int(N_), mp.mpf(c_))
        if key in tab:
            dup += 1
        tab[key] = (E_, f_)
    P(f"    cles (N,c) distinctes : {len(tab)} ; doublons : {dup}")
    ok_table = {}
    for cs in CASES:
        E_, f_ = tab[(cs["N"], mp.mpf(cs["c"]))]
        okv = (E_ == cs["T"]); okf = (f_ == cs["cam"])
        nocc = html.count(cs["T"])
        ok_table[cs["tag"]] = okv and okf and nocc == 1
        P(f"    {cs['tag']} N={cs['N']} c={cs['c']} : table={E_} (annonce {cs['T']}) lien xyz={f_} "
          f"(attendu {cs['cam']}) occurrences de la valeur dans la page={nocc} -> "
          f"{'OK' if ok_table[cs['tag']] else 'ECART'}")

    # ---------------- controles 2-3 : haute precision ----------------
    jobs = []
    for cs in CASES:
        jobs.append((P3 + "candidats/" + cs["cand"], cs["c"]))
        jobs.append((P3 + "cambridge_xyz/" + cs["cam"], cs["c"]))
        if cs["old"]:
            jobs.append((BASE + "configurations/" + cs["old"], cs["c"]))
    pool = Pool(4)
    t = time.time()
    mpres = {r["path"]: r for r in pool.map(mp_job, jobs, chunksize=1)}
    P(f"\n[2-3] ENERGIES mpmath 40 chiffres ({time.time() - t:.0f} s). 'brut' = coordonnees du fichier ; "
      f"'certifie' = z tronque a [-zm,zm] et r recalcule = c cosh(z/c).")

    verdict = {}
    info = {}
    for cs in CASES:
        tag = cs["tag"]; c = float(cs["c"]); zm = c * np.arccosh(1 / c)
        P("\n" + "-" * 100)
        P(f"{tag} : N={cs['N']} c={cs['c']}  zm={mpres[P3 + 'candidats/' + cs['cand']]['zm']}")
        files = [("candidat", P3 + "candidats/" + cs["cand"]), ("cambridge", P3 + "cambridge_xyz/" + cs["cam"])]
        if cs["old"]:
            files.append(("27/12", BASE + "configurations/" + cs["old"]))
        E = {}
        Q = {}
        for name, path in files:
            r = mpres[path]
            n, com, spts = read_xyz(path)
            q, X = to_q(spts, c, zm)
            Q[name] = q
            dsort = pair_dists_sorted(X)
            Ef = EG(q, c)[0]
            E[name] = (mp.mpf(r["e_raw"]), mp.mpf(r["e_prj"]))
            P(f"  {name:9s} N_annonce={r['n_decl']} N_lu={r['n']}  commentaire: {com[:70]}")
            P(f"            residu surface max={r['res_surf']:.3e}  max(|z|-zm)={r['exc_z']:+.3e}  "
              f"max(r)-1={r['rmax_m1']:+.3e}  d_min={dsort[0]:.6f} (2e plus petite {dsort[1]:.6f})")
            P(f"            E_brut    ={mp.nstr(E[name][0], 24)}")
            P(f"            E_certifie={mp.nstr(E[name][1], 24)}  (certifie-brut={float(E[name][1] - E[name][0]):+.2e}; "
              f"float64-certifie={float(mp.mpf(Ef) - E[name][1]):+.2e})")
        Ec = E["candidat"][1]; Ecr = E["candidat"][0]
        Ecam = E["cambridge"][0]
        Tv = mp.mpf(cs["T"])
        P(f"  Cambridge recalcule - table = {float(Ecam - Tv):+.3e}   (certifie - table = {float(E['cambridge'][1] - Tv):+.3e})")
        dT = Tv - Ec
        s_E = mp.nstr(Ecr, 14, strip_zeros=False)
        P(f"  CANDIDAT : E (10 dec.) brut={float(Ecr):.10f} certifie={float(Ec):.10f}  annonce={cs['E']}  "
          f"ecart brut-annonce={float(Ecr - mp.mpf(cs['E'])):+.2e}")
        P(f"  table - candidat(certifie) = {float(dT):.6f}   (annonce {cs['dT']})   "
          f"Cambridge recalcule - candidat = {float(Ecam - Ec):.6f}")
        okE = abs(Ecr - mp.mpf(cs["E"])) < mp.mpf("6e-11") and abs(Ec - mp.mpf(cs["E"])) < mp.mpf("1e-9")
        okdT = abs(dT - mp.mpf(cs["dT"])) < mp.mpf("6e-7")
        okdO = True
        if cs["old"]:
            dO = E["27/12"][0] - Ec
            okdO = abs(dO - mp.mpf(cs["dO"])) < mp.mpf("6e-7")
            P(f"  valeur 27/12 - candidat = {float(dO):.6f}   (annonce {cs['dO']})   "
              f"table - valeur 27/12 = {float(Tv - E['27/12'][0]):.6f}")
        # le fichier Cambridge est arrondi a 10 decimales : les points du bord sortent du domaine de ~1e-11,
        # d'ou un ecart brut de ~1e-7 (multiplicateurs ~100 par point) ; le test porte sur l'energie certifiee.
        okcam = abs(E["cambridge"][1] - Tv) < mp.mpf("2e-8") and abs(Ecam - Tv) < mp.mpf("1e-6")

        # ---------------- controle 4 : minimum local contraint ----------------
        rep = tangent_report(Q["candidat"], c, zm)
        P(f"  [4] gradient tangent (unites d'arc) : max|g_theta|={rep['gt_max']:.3e}  max|g_meridien| points libres="
          f"{rep['gm_free_max']:.3e}  violation au bord={rep['viol_bord_max']:.3e}")
        P(f"      points au bord : haut={rep['ntop']} bas={rep['nbot']}  multiplicateurs min={rep['mult_min']:.4f} "
          f"max={rep['mult_max']:.4f} somme={rep['mult_sum']:.3f}")
        hr = hessian_report(Q["candidat"], c, zm, rep)
        P(f"      hessien projete ({hr['dim']} variables, {hr['n_fix']} z fixes au bord, {hr['n_weak']} faiblement actifs) : "
          f"5 plus petites v.p. = " + " ".join(f"{v:+.3e}" for v in hr["ev_low"]) + f"  max={hr['ev_max']:.2e}")
        P(f"      (controle hessien analytique vs differences finies : err rel {hr['fd_err']:.1e}, asymetrie {hr['sym']:.1e}; "
          f"1 v.p. nulle attendue = rotation autour de l'axe)")
        gmax = max(rep["gt_max"], rep["gm_free_max"], rep["viol_bord_max"])
        okmin = gmax < 1e-6 and hr["ev_low"][0] > -1e-6 and hr["ev_low"][1] > 1e-6
        # meme controle sur Cambridge pour reference
        repc = tangent_report(Q["cambridge"], c, zm, tol_act=2e-10)
        P(f"      reference Cambridge (fichier a 10 decimales) : max|g_theta|={repc['gt_max']:.3e} "
          f"max|g_mer| libres={repc['gm_free_max']:.3e} bord haut/bas={repc['ntop']}/{repc['nbot']}")

        # ---------------- structure ----------------
        for other in [k for k in ("cambridge", "27/12") if k in Q]:
            dmax, drms, dz = struct_compare(Q["candidat"], Q[other], c)
            area = 2 * np.pi * c * (zm + 0.5 * c * np.sinh(2 * zm / c))
            a_sp = np.sqrt(area / cs["N"])
            fr, med, far = match_fraction(Q["candidat"], Q[other], c, a_sp)
            P(f"  structure candidat vs {other:9s}: max|ecart distances triees|={dmax:.4f} rms={drms:.5f} ; "
              f"max|ecart z tries| (min sur z->-z)={dz:.4f}")
            P(f"            meilleur appariement (rotation + reflexions) : {100 * fr:.1f} % des points a moins de 0.25a "
              f"(a={a_sp:.4f}), deplacement median={med:.4f}, {far} points a plus de 0.5a")
        for name in Q:
            tol = 2e-10 if name == "cambridge" else 1e-12
            r_ = tangent_report(Q[name], c, zm, tol_act=tol)
            hi, he = degree_hist(Q[name], c, zm)
            P(f"  coordinences {name:9s}: bord haut/bas={r_['ntop']}/{r_['nbot']}  interieur {hi}  bord {he}")

        info[tag] = dict(Ec=float(Ec), Q=Q, c=c, zm=zm)
        verdict[tag] = dict(table=ok_table[tag], E=bool(okE), dT=bool(okdT), dO=bool(okdO), cam=bool(okcam),
                            minimum=bool(okmin), gmax=gmax)

    # ---------------- controle 5 : test adverse de retouche ----------------
    P("\n" + "=" * 100)
    P(f"[5] TEST ADVERSE DE RETOUCHE (L-BFGS-B en (theta,z), bornes sur z ; budget {budget:.0f} s par depart)")
    rj = []
    seed = 20261228
    for cs in CASES:
        tag = cs["tag"]
        rj.append((tag + "/cambridge", P3 + "cambridge_xyz/" + cs["cam"], cs["c"], info[tag]["Ec"], budget, seed)); seed += 1
        if cs["old"]:
            rj.append((tag + "/27-12", BASE + "configurations/" + cs["old"], cs["c"], info[tag]["Ec"], budget, seed)); seed += 1
        # temoin : le candidat lui-meme relaxe par mon minimiseur (doit rester sur place)
    t = time.time()
    rres = pool.map(retouche_job, rj, chunksize=1)
    pool.close(); pool.join()
    beaten = {cs["tag"]: False for cs in CASES}
    for label, txt, bE, E0 in rres:
        P(txt)
        tag = label.split("/")[0]
        if bE <= info[tag]["Ec"] + 1e-8:
            beaten[tag] = True
    P(f"    (duree test 5 : {time.time() - t:.0f} s)")
    # temoin
    P("    temoin : candidat relaxe par mon minimiseur")
    for cs in CASES:
        tag = cs["tag"]
        qc, Ecr_, nf = relax(info[tag]["Q"]["candidat"], info[tag]["c"], info[tag]["zm"])
        mv = np.abs(embed(qc, info[tag]["c"]) - embed(info[tag]["Q"]["candidat"], info[tag]["c"])).max()
        P(f"      {tag}: E apres relaxation - E candidat = {Ecr_ - info[tag]['Ec']:+.2e} ; deplacement max = {mv:.2e} ; nfev={nf}")

    # ---------------- synthese ----------------
    P("\n" + "=" * 100)
    P("SYNTHESE")
    for cs in CASES:
        v = verdict[cs["tag"]]
        allok = v["table"] and v["E"] and v["dT"] and v["dO"] and v["cam"]
        P(f"  {cs['tag']} : valeur table={'OK' if v['table'] else 'NON'} | E annoncee={'OK' if v['E'] else 'NON'} | "
          f"ecart table={'OK' if v['dT'] else 'NON'} | ecart 27/12={'OK' if v['dO'] else 'NON'} | "
          f"fichier Cambridge redonne la table={'OK' if v['cam'] else 'NON'} | minimum local={'OK' if v['minimum'] else 'NON'} "
          f"(grad max {v['gmax']:.1e}) | retouche simple atteint le candidat={'OUI' if beaten[cs['tag']] else 'non'}"
          f"  ==> {'CONFIRMEE' if allok else 'REFUTEE'}")
    P(f"duree totale : {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
