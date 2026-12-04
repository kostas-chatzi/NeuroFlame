"""
Mean-field theory for the all2all cosine E/I ring (NeuroFlame `Network`, SYN_DYN=0).
Everything is exact for the rate model: recurrent input only carries harmonics 0 and 1.
Time in seconds, rates in the model's units.
"""
import numpy as np
from dataclasses import dataclass
from scipy.optimize import fsolve


@dataclass
class RingParams:
    J: np.ndarray          # (2,2) post x pre; GAIN and 1/sqrt(Ka) already applied
    kappa: np.ndarray      # (2,2)
    h: np.ndarray          # (2,)  feedforward drive  Ja0 * sqrt(Ka0) * M0
    thr: np.ndarray        # (2,)  thresholds (initial thresholds if adaptation is on)
    tau: np.ndarray        # (2,)  rate time constants
    R: float = 0.0         # NMDA ratio (0 = off)
    tau_n: tuple = (1.5, 1.5)
    A: float = 0.0         # adaptation strength (0 = off)
    tau_a: float = 100.0

    @classmethod
    def from_cfg(cls, c):
        """c: merged dict (defaults.yml + yml + kwargs)."""
        assert not any('spec' in str(t) for t in np.ravel(c['PROBA_TYPE'])), "cos_spec not handled"
        K = 1.0 if 'all2all' in c['CON_TYPE'] else c['K']
        Ka = np.array([K * f if c.get('FRAC_K') else K for f in c['frac']], float)
        J = c['GAIN'] * np.array(c['Jab'], float).reshape(2, 2) / np.sqrt(Ka)[None, :]
        return cls(J=J,
                   kappa=np.array(c['KAPPA'], float).reshape(2, 2),
                   h=np.array(c['Ja0'], float) * np.sqrt(Ka[0]) * c.get('M0', 1.0),
                   thr=np.array(c['THRESH'], float),
                   tau=np.array(c['TAU'], float),
                   R=float(c['R_NMDA']) if c.get('IF_NMDA') else 0.0,
                   tau_n=tuple(np.broadcast_to(c['TAU_NMDA'], 2)),
                   A=float(c['A_ADAPT']) if c.get('IF_ADAPT') else 0.0,
                   tau_a=float(np.mean(c['TAU_ADAPT'])))

    # coupling of harmonic k (NMDA copy of the E-presynaptic weights included)
    def W(self, k):
        Wk = self.J * (1.0 if k == 0 else self.kappa / 2.0)
        Wk = Wk.copy()
        Wk[:, 0] *= 1.0 + self.R
        return Wk


def stim_harmonics(I0, sigma0, M0=1.0):
    """Mean and cos-coefficient of I0*relu(1+sigma0 cos)/(1+sigma0) (sigma0<=1)."""
    return I0 / (1 + sigma0) * M0, I0 * sigma0 / (1 + sigma0) * M0


def _eff(p, adapted):
    """thresholds and E gain. adapted=True: fully adapted E cells, theta_E = A r_E => r_E = relu(h)/(1+A)."""
    thr, gE = p.thr.copy(), 1.0
    if adapted and p.A > 0:
        thr[0], gE = 0.0, 1.0 / (1.0 + p.A)
    return thr, np.array([gE, 1.0])


# ---------------------------------------------------------------- homogeneous state
def homogeneous_states(p, adapted=False):
    """Fixed points with uniform rates; returns list of rate vectors (active-set enumeration)."""
    thr, g = _eff(p, adapted)
    W0 = p.W(0)
    out = []
    for act in [(1, 1), (1, 0), (0, 1), (0, 0)]:
        m = np.diag(np.array(act, float) * g)
        try:
            r = np.linalg.solve(np.eye(2) - m @ W0, m @ (p.h - thr))
        except np.linalg.LinAlgError:
            continue
        net = p.h - thr + W0 @ r
        if all(r[i] > 1e-9 for i in range(2) if act[i]) and all(net[i] <= 1e-9 for i in range(2) if not act[i]):
            out.append(r)
    return out


def mode_eigs(p, k, r_star, adapt=False):
    """Eigenvalues (1/s) of the linearised dynamics for Fourier mode k (0 or 1) about a
    homogeneous state. adapt=True adds the slow adaptation variable."""
    Wk = p.J * (1.0 if k == 0 else p.kappa / 2.0)       # raw: NMDA enters through its own state
    g = (np.asarray(r_star) > 1e-9).astype(float)
    nm, ad = p.R > 0, (adapt and p.A > 0)
    n = 2 + (2 if nm else 0) + (1 if ad else 0)
    M = np.zeros((n, n)); t = p.tau
    M[0, 0] = (-1 + g[0] * Wk[0, 0]) / t[0]; M[0, 1] = g[0] * Wk[0, 1] / t[0]
    M[1, 0] = g[1] * Wk[1, 0] / t[1];        M[1, 1] = (-1 + g[1] * Wk[1, 1]) / t[1]
    i = 2
    if nm:
        for a in range(2):
            M[a, i + a] = g[a] / t[a]
            M[i + a, 0] = p.R * Wk[a, 0] / p.tau_n[a]
            M[i + a, i + a] = -1.0 / p.tau_n[a]
        i += 2
    if ad:
        M[0, i] = -g[0] / t[0]; M[i, 0] = p.A / p.tau_a; M[i, i] = -1.0 / p.tau_a
    return np.linalg.eigvals(M)


# ---------------------------------------------------------------- bump (nonlinear) state
def fourier_relu(h0, h1):
    """(mean, cos-coefficient) of r(theta) = [h0 + h1 cos(theta)]_+ ."""
    s, a = (1.0 if h1 >= 0 else -1.0), abs(h1)
    if a < 1e-12:
        return max(h0, 0.0), 0.0
    if h0 >= a:
        return h0, s * a
    if h0 <= -a:
        return 0.0, 0.0
    th = np.arccos(-h0 / a)
    return a / np.pi * (np.sin(th) - th * np.cos(th)), s * a / np.pi * (th - np.sin(th) * np.cos(th))


def bump_states(p, I0=0.0, sigma0=1.0, adapted=False, n_start=60, seed=0):
    """Self-consistent bump solutions. I0 != 0 includes the stimulus; I0 = 0 asks whether a bump
    persists with the stimulus off. m1 = r1_E equals decode_bump's m1 for the E population."""
    thr, g = _eff(p, adapted)
    W0, W1 = p.W(0), p.W(1)
    s0, s1 = stim_harmonics(I0, sigma0)

    def rhs(x):
        r0 = np.zeros(2); r1 = np.zeros(2)
        for a in range(2):
            r0[a], r1[a] = fourier_relu(x[2 * a], x[2 * a + 1])
        r0, r1 = g * r0, g * r1
        h0 = p.h - thr + W0 @ r0; h1 = W1 @ r1
        h0[0] += s0; h1[0] += s1
        return np.array([h0[0], h1[0], h0[1], h1[1]]), r0, r1

    rng, sols = np.random.default_rng(seed), []
    for _ in range(n_start):
        x0 = np.array([rng.normal(0, 2), rng.uniform(0.05, 4), rng.normal(0, 2), rng.uniform(0.05, 4)])
        x, info, ier, _ = fsolve(lambda x: x - rhs(x)[0], x0, full_output=True)
        if ier != 1 or np.abs(x - rhs(x)[0]).max() > 1e-8 or x[1] < 1e-3:
            continue
        _, r0, r1 = rhs(x)
        if r1[0] < 1e-3:
            continue
        sol = dict(x=x.copy(), peakE=g[0] * max(x[0] + abs(x[1]), 0.0), m1=r1[0], r0E=r0[0], r0I=r0[1], r1I=r1[1],
                   width_E=(np.degrees(np.arccos(np.clip(-x[0] / x[1], -1, 1))) if abs(x[0]) < x[1] else
                            (180.0 if x[0] >= x[1] else 0.0)))
        if not any(abs(sol['m1'] - s['m1']) < 1e-5 for s in sols):
            sols.append(sol)
    return sorted(sols, key=lambda s: s['m1'])


# ---------------------------------------------------------------- bump stability (field-level Jacobian)
def bump_jacobian_eigs(p, sol, adapt=False, Ng=90, sectors=False):
    """Eigenvalues (1/s) of the exact linearisation about a bump fixed point, on a Ng-point ring
    (E and I populations each discretised with Ng points).
    adapt=False: thresholds frozen (use the fixed point from adapted=False).
    adapt=True : slow adaptation variable included (use the fixed point from adapted=True)."""
    x = sol['x']; th = 2 * np.pi * np.arange(Ng) / Ng
    cosd = np.cos(th[:, None] - th[None, :])
    mask = [(x[2 * a] + x[2 * a + 1] * np.cos(th)) > 1e-9 for a in range(2)]
    nm, ad = p.R > 0, (adapt and p.A > 0)
    n = 2 + (2 if nm else 0) + (1 if ad else 0)
    M = np.zeros((n * Ng, n * Ng)); I = np.eye(Ng)
    blk = lambda i, j: (slice(i * Ng, (i + 1) * Ng), slice(j * Ng, (j + 1) * Ng))
    C = [[p.J[a, b] / Ng * (1 + p.kappa[a, b] * cosd) for b in range(2)] for a in range(2)]
    for a in range(2):
        D = np.diag(mask[a].astype(float)) / p.tau[a]
        M[blk(a, a)] += -I / p.tau[a]
        for b in range(2):
            M[blk(a, b)] += D @ C[a][b]
        if nm:
            M[blk(a, 2 + a)] += D
            M[blk(2 + a, 0)] += p.R * C[a][0] / p.tau_n[a]
            M[blk(2 + a, 2 + a)] += -I / p.tau_n[a]
    if ad:
        i = 2 + (2 if nm else 0)
        M[blk(0, i)] += -np.diag(mask[0].astype(float)) / p.tau[0]
        M[blk(i, 0)] += p.A * I / p.tau_a
        M[blk(i, i)] += -I / p.tau_a
    if not sectors:
        return np.linalg.eigvals(M)
    # The bump is mirror-symmetric about theta=0, so M commutes with the reflection i -> -i.
    # Even sector: amplitude / width modes.  Odd sector: translation mode (exactly 0) and its partners.
    from scipy.linalg import block_diag
    rev = (-np.arange(Ng)) % Ng
    def basis(sign):
        cols, seen = [], set()
        for i in range(Ng):
            if i in seen: continue
            j = rev[i]; seen |= {i, j}; v = np.zeros(Ng)
            if i == j:
                if sign > 0: v[i] = 1; cols.append(v)
            else:
                v[i] = 1; v[j] = sign; cols.append(v / np.sqrt(2))
        return np.array(cols).T
    out = []
    for sg in (+1, -1):
        B = block_diag(*[basis(sg)] * n)
        out.append(np.linalg.eigvals(B.T @ M @ B))
    return out   # [even eigenvalues, odd eigenvalues]

# ---------------------------------------------------------------- one-call summary
TOL = 1e-3   # 1/s, margin for the amplitude (even) sector; the translation mode is removed explicitly

def _bump_report(p, sol, adapt, Ng):
    ev_even, ev_odd = bump_jacobian_eigs(p, sol, adapt=adapt, Ng=Ng, sectors=True)
    ev_even = ev_even[np.argsort(-ev_even.real)]
    ev_odd = ev_odd[np.argsort(np.abs(ev_odd))]
    translation, rest_odd = ev_odd[0], ev_odd[1:]          # the Goldstone mode is the odd eigenvalue closest to 0
    lam_amp = ev_even[0]
    lam_odd = rest_odd[np.argmax(rest_odd.real)]
    stable = bool(lam_amp.real < -TOL and lam_odd.real < -TOL)
    return dict(m1=sol['m1'], r0E=sol['r0E'], peakE=sol['peakE'], width_E=sol['width_E'], stable=stable,
                lam_amp=lam_amp, lam_odd=lam_odd, lam_translation=translation)


def analyse(p, adapted=False, Ng=90, m1_max=30.0):
    """Classify the network about the uniform state and its bump states.
    adapted=False: thresholds fixed at THRESH (fast timescale, fresh adaptation).
    adapted=True : adaptation fully developed (theta_E = A r_E); stability includes the slow variable."""
    out = dict(adapted=adapted, hom=[], bumps=[])
    for r in homogeneous_states(p, adapted):
        e0, e1 = mode_eigs(p, 0, r, adapted), mode_eigs(p, 1, r, adapted)
        l0, l1 = e0[np.argmax(e0.real)], e1[np.argmax(e1.real)]
        out['hom'].append(dict(r=r, k0=l0, k1=l1, stable=bool(l0.real < 0 and l1.real < 0)))
    for sol in bump_states(p, 0.0, adapted=adapted):
        out['bumps'].append(_bump_report(p, sol, adapted, Ng))

    stab_h = [h for h in out['hom'] if h['stable']]
    # stable bumps with unphysiologically large amplitude are mathematically valid but unreachable: ignore
    stab_b = [b for b in out['bumps'] if b['stable'] and b['m1'] <= m1_max]
    if stab_h and stab_b:
        out['label'] = 'bistable: bump persists'
    elif stab_h and out['bumps']:
        out['label'] = 'bump decays; runaway if driven past the unstable bump'
        out['m1_saddle'] = min(b['m1'] for b in out['bumps'])
    elif stab_h:
        out['label'] = 'bump decays'
    elif stab_b:
        out['label'] = 'spontaneous bump'
    elif out['hom'] and out['hom'][0]['k0'].real > 0:
        out['label'] = 'runaway' if abs(out['hom'][0]['k0'].imag) < 1e-6 else 'oscillation (k=0)'
    else:
        out['label'] = 'unstable / no stable state'
    # decay time of a bump perturbation in the uniform state (k=1), if that state is stable
    out['tau_decay'] = (-1.0 / stab_h[0]['k1'].real) if stab_h and stab_h[0]['k1'].real < 0 else np.inf
    return out




# ---------------------------------------------------------------- phase maps
def set_param(c, name, v):
    """Convenience lenses on the config dict (returns a modified copy)."""
    c = {k: (list(v_) if isinstance(v_, (list, tuple)) else v_) for k, v_ in c.items()}
    if name == 'JEE':   c['Jab'][0] = v
    elif name == 'JEI': c['Jab'][1] = v
    elif name == 'JIE': c['Jab'][2] = v
    elif name == 'JII': c['Jab'][3] = v
    elif name == 'kEE': c['KAPPA'][0] = v
    elif name == 'kEI': c['KAPPA'][1] = v
    elif name == 'kIE': c['KAPPA'][2] = v
    elif name == 'JaE': c['Ja0'][0] = v
    elif name == 'JaI': c['Ja0'][1] = v
    elif name == 'thrE': c['THRESH'][0] = v
    elif name == 'thrI': c['THRESH'][1] = v
    elif name == 'R':   c['R_NMDA'], c['IF_NMDA'] = v, int(v > 0)
    elif name == 'A':   c['A_ADAPT'], c['IF_ADAPT'] = v, int(v > 0)
    elif name == 'GAIN': c['GAIN'] = v
    else: c[name] = v
    return c


PHASES = ['bump decays', 'bump decays; runaway if driven past the unstable bump', 'bistable: bump persists',
          'spontaneous bump', 'runaway', 'oscillation (k=0)', 'unstable / no stable state']
COLORS = ['#d9d9d9', '#f4b183', '#2e8b57', '#4472c4', '#c00000', '#7030a0', '#404040']


def phase_map(cfg, xname, xs, yname, ys, adapted=False, Ng=60, m1_max=30.0):
    """Grid of analyse() labels (indices into PHASES) plus m1 of the stable bump and k=1 decay time."""
    lab = np.zeros((len(ys), len(xs)), int); m1 = np.full(lab.shape, np.nan); tau = np.full(lab.shape, np.nan)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            p = RingParams.from_cfg(set_param(set_param(cfg, xname, x), yname, y))
            a = analyse(p, adapted=adapted, Ng=Ng, m1_max=m1_max)
            lab[i, j] = PHASES.index(a['label'])
            sb = [b['m1'] for b in a['bumps'] if b['stable'] and b['m1'] <= m1_max]
            if sb: m1[i, j] = max(sb)
            tau[i, j] = a['tau_decay']
    return lab, m1, tau


def plot_phase_map(lab, xs, ys, xname, yname, ax=None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    ax = ax or plt.gca()
    ax.imshow(lab, origin='lower', aspect='auto', cmap=ListedColormap(COLORS), vmin=-.5, vmax=len(PHASES) - .5,
              extent=[xs[0], xs[-1], ys[0], ys[-1]], interpolation='nearest')
    ax.set_xlabel(xname); ax.set_ylabel(yname)
    used = sorted(set(lab.ravel()))
    ax.legend(handles=[Patch(color=COLORS[k], label=PHASES[k]) for k in used], fontsize=7, loc='upper left',
              bbox_to_anchor=(1.01, 1))


# ---------------------------------------------------------------- parameter search
SEARCH_BOUNDS = dict(JEE=(0.5, 4), JEI=(-4, -0.5), JIE=(0.5, 4), JII=(-3, -0.2),
                     kEE=(0, 6), kEI=(0, 3), kIE=(0, 3), JaE=(0.2, 3), JaI=(0.2, 3))


def _best_bump(cfg, regime, m1_range, Ng):
    """Most stable acceptable bump of cfg in the requested regime, or None."""
    a = analyse(RingParams.from_cfg(cfg), Ng=Ng)
    ok_label = {'any': ('spontaneous bump', 'bistable: bump persists'),
                'bistable': ('bistable: bump persists',),
                'spontaneous': ('spontaneous bump',)}[regime]
    if a['label'] not in ok_label:
        return None
    cand = [b for b in a['bumps'] if b['stable'] and m1_range[0] <= b['m1'] <= m1_range[1]]
    if not cand:
        return None
    b = max(cand, key=lambda b: -max(b['lam_amp'].real, b['lam_odd'].real))
    b = dict(b); b['label'] = a['label']; b['hom'] = a['hom']
    b['margin'] = -max(b['lam_amp'].real, b['lam_odd'].real)
    return b


def find_ring(cfg, n=3000, bounds=None, regime='any', m1_range=(0.5, 5.0), robust_R=(0.0, 0.1, 0.2),
              robust_thrE=(0.0, 0.3), margin_cap=1.0, m1_target=2.0, min_peak_ratio=1.5, seed=0, keep=10, Ng=60,
              verbose=True):
    """Random search for ring parameters with a stable bump that stays stable when NMDA (R in robust_R)
    and a uniform threshold shift of E cells (adaptation proxy, robust_thrE) are added.
    regime: 'any' | 'bistable' | 'spontaneous'.  Returns a list of dicts sorted by robust margin (1/s)."""
    bounds = bounds or SEARCH_BOUNDS
    rng = np.random.default_rng(seed)
    found = []
    for it in range(n):
        v = {k: rng.uniform(*b) for k, b in bounds.items()}
        c = cfg
        for k, x in v.items():
            c = set_param(c, k, x)
        c0 = set_param(c, 'R', robust_R[0])
        b0 = _best_bump(c0, regime, m1_range, Ng)
        if b0 is None or b0['margin'] <= 0:
            continue
        base_E = b0['hom'][0]['r'][0] if b0['hom'] else 0.0
        if b0['peakE'] < min_peak_ratio * base_E:      # delay activity must exceed baseline firing
            continue
        worst, m1s = b0['margin'], [b0['m1']]
        ok = True
        for R in robust_R:
            for dthr in robust_thrE:
                if R == robust_R[0] and dthr == robust_thrE[0]:
                    continue
                cc = set_param(set_param(c, 'R', R), 'thrE', cfg['THRESH'][0] + dthr)
                b = _best_bump(cc, regime, m1_range, Ng)
                if b is None or b['margin'] <= 0:
                    ok = False; break
                worst = min(worst, b['margin']); m1s.append(b['m1'])
            if not ok:
                break
        if ok:
            found.append(dict(params=v, margin=worst, m1=b0['m1'], peak_E=b0['peakE'], m1_range=(min(m1s), max(m1s)),
                              label=b0['label'], baseline_r=(b0['hom'][0]['r'] if b0['hom'] else None)))
    found.sort(key=lambda f: (-min(f['margin'], margin_cap), abs(f['m1'] - m1_target)))
    if verbose:
        print(f'{len(found)} robust solutions out of {n} samples')
    return found[:keep]
