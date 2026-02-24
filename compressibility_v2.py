"""
=======================================================================
Algorithmic Compressibility of Dimensionless Physical Constants
Under Bounded Symbolic Grammars
=======================================================================

Author  : Judicael Brindel, Independent Researcher, Cotonou, Benin
ORCID   : 0009-0007-4590-9874
Date    : February 2026

FROZEN PARAMETERS
-----------------
Grammar G :
  Constants     : {pi, e, phi, sqrt2, sqrt3, sqrt5}
  Coefficients  : a/b, a in [-50,50], b in [1,20]
  Operations    : +, -, x, div, pow, sqrt, log, exp
  Depth         : d = 3

Complexity metric S(e) :
  S = W1*N_op + W2*depth + W3*N_const + W4*sum(log2(1+|coeff|))
  Weights: W1=1.0, W2=0.8, W3=0.5, W4=0.3

S_INF = 1000.0  (fixed, not data-dependent)

Seed : 42
N    : 5,000,000

Changes from v1:
  - Physical constants: 5 -> 15
  - Random controls: 20 -> 40
  - S_INF fixed at 1000.0 (not dynamic)
=======================================================================
"""

import math
import random
import json
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

# ===================================================================
# FROZEN PARAMETERS
# ===================================================================

SEED     = 42
N_TREES  = 5_000_000
DEPTH    = 3
W1, W2, W3, W4 = 1.0, 0.8, 0.5, 0.3
S_INF    = 1000.0   # fixed proxy for "no match found"

phi = (1 + math.sqrt(5)) / 2
CONSTANTS = {
    'pi':    math.pi,
    'e':     math.e,
    'phi':   phi,
    'sqrt2': math.sqrt(2),
    'sqrt3': math.sqrt(3),
    'sqrt5': math.sqrt(5),
}

# Random controls: 40 numbers, fixed seed
random.seed(SEED)
RANDOM_CONTROLS = {}
for i in range(40):
    v = random.uniform(0, 500000)
    e = random.uniform(1, 1000)
    RANDOM_CONTROLS[f'rand_{i+1:02d}'] = (v, e)

# ===================================================================
# TARGETS
# ===================================================================

TARGETS = {
    # A) Dimensionless physical constants (15 total)
    # Mass ratios (relative to electron mass)
    'alpha_inv':    (137.035999084,              0.000000021),
    'mp_me':        (1836.15267343,              0.001),
    'mt_me':        (337711.0,                   568.0),
    'mb_me':        (8185.9,                     40.93),
    'mc_me':        (2394.2,                     11.97),
    'ms_me':        (182.5,                      17.6),
    'mtau_me':      (3477.23,                    0.23),
    'mmu_me':       (206.7682830,                0.0000046),
    # Coupling constants
    'alphas':       (0.1180,                     0.0009),
    'sin2_thetaW':  (0.23122,                    0.00003),
    # Mass ratios (relative to proton mass)
    'me_mp':        (1/1836.15267343,            1e-9),
    'mmu_mp':       (206.7682830/1836.15267343,  1e-6),
    'mtau_mp':      (3477.23/1836.15267343,      0.001),
    'mb_mp':        (8185.9/1836.15267343,       0.03),
    'mc_mp':        (2394.2/1836.15267343,       0.01),
    # B) Mathematical constants
    'pi':           (math.pi,                    1e-10),
    'e_euler':      (math.e,                     1e-10),
    'zeta3':        (1.2020569032,               1e-10),
    'gamma_EM':     (0.5772156649,               1e-10),
}
for name, (v, e) in RANDOM_CONTROLS.items():
    TARGETS[name] = (v, e)

CATEGORIES = {
    'physical': [
        'alpha_inv', 'mp_me', 'mt_me', 'mb_me', 'mc_me',
        'ms_me', 'mtau_me', 'mmu_me', 'alphas', 'sin2_thetaW',
        'me_mp', 'mmu_mp', 'mtau_mp', 'mb_mp', 'mc_mp',
    ],
    'mathematical': ['pi', 'e_euler', 'zeta3', 'gamma_EM'],
    'random':       list(RANDOM_CONTROLS.keys()),
}

# ===================================================================
# SYNTAX TREE
# ===================================================================

class Node:
    def __init__(self, kind, val=None, children=None, op=None):
        self.kind     = kind
        self.val      = val
        self.children = children or []
        self.op       = op

    def evaluate(self):
        if self.kind == 'int':   return float(self.val)
        if self.kind == 'rat':   return self.val[0] / self.val[1]
        if self.kind == 'const': return CONSTANTS[self.val]
        if self.kind == 'unary':
            x = self.children[0].evaluate()
            if self.op == 'neg':  return -x
            if self.op == 'inv':
                if abs(x) < 1e-15: raise ValueError
                return 1.0 / x
            if self.op == 'sqrt':
                if x < 0: raise ValueError
                return math.sqrt(x)
            if self.op == 'log':
                if x <= 0: raise ValueError
                return math.log(x)
            if self.op == 'exp':
                if x > 20: raise ValueError
                r = math.exp(x)
                if not math.isfinite(r): raise ValueError
                return r
            if self.op == 'sq':  return x * x
            if self.op == 'cb':  return x * x * x
        if self.kind == 'binary':
            x = self.children[0].evaluate()
            y = self.children[1].evaluate()
            if self.op == 'add': return x + y
            if self.op == 'sub': return x - y
            if self.op == 'mul': return x * y
            if self.op == 'div':
                if abs(y) < 1e-15: raise ValueError
                return x / y
            if self.op == 'pow':
                if abs(x) > 1e6: raise ValueError
                if x < 0 and not float(y).is_integer(): raise ValueError
                r = x ** float(y)
                if not math.isfinite(r): raise ValueError
                return r
        raise ValueError

    def _stats(self):
        if self.kind == 'int':
            return (0, 1, 0, math.log2(1 + abs(self.val)))
        if self.kind == 'rat':
            return (0, 1, 0, math.log2(1 + abs(self.val[0])))
        if self.kind == 'const':
            return (0, 1, 1, 0.0)
        if self.kind == 'unary':
            n, d, nc, cs = self.children[0]._stats()
            return (n + 1, d + 1, nc, cs)
        if self.kind == 'binary':
            n1, d1, nc1, cs1 = self.children[0]._stats()
            n2, d2, nc2, cs2 = self.children[1]._stats()
            return (n1 + n2 + 1, max(d1, d2) + 1, nc1 + nc2, cs1 + cs2)
        return (0, 0, 0, 0.0)

    def complexity(self):
        n_op, depth, n_const, coeff_sum = self._stats()
        return W1 * n_op + W2 * depth + W3 * n_const + W4 * coeff_sum


def random_tree(max_depth=3, cur=0):
    p_leaf = 0.25 + 0.35 * cur
    if cur >= max_depth or random.random() < p_leaf:
        c = random.random()
        if c < 0.35:
            return Node('const', val=random.choice(list(CONSTANTS.keys())))
        elif c < 0.70:
            n = random.choice([x for x in range(-50, 51) if x != 0])
            return Node('int', val=n)
        else:
            a = random.choice([x for x in range(-50, 51) if x != 0])
            b = random.randint(1, 20)
            return Node('rat', val=(a, b))
    else:
        kind = random.choice(['unary', 'binary', 'binary'])
        if kind == 'unary':
            op = random.choice(['neg', 'inv', 'sqrt', 'log', 'exp', 'sq', 'cb'])
            return Node('unary', op=op, children=[random_tree(max_depth, cur + 1)])
        else:
            op = random.choice(['add', 'sub', 'mul', 'mul', 'mul', 'div', 'pow'])
            return Node('binary', op=op,
                        children=[random_tree(max_depth, cur + 1),
                                  random_tree(max_depth, cur + 1)])

# ===================================================================
# MAIN TEST
# ===================================================================

def run_test(target_val, target_err, n=N_TREES, max_depth=DEPTH):
    random.seed(SEED)
    n_valid      = 0
    n_1sigma     = 0
    n_abs        = 0
    n_rel        = 0
    S_min_1sigma = float('inf')

    for _ in range(n):
        try:
            tree = random_tree(max_depth=max_depth)
            val  = tree.evaluate()
            if not math.isfinite(val):
                continue
            S = tree.complexity()
            n_valid += 1

            sigma   = abs(val - target_val) / target_err
            abs_err = abs(val - target_val)
            rel_err = abs_err / abs(target_val) if target_val != 0 else float('inf')

            if sigma <= 1.0:
                n_1sigma += 1
                if S < S_min_1sigma:
                    S_min_1sigma = S
            if abs_err <= 1e-6:
                n_abs += 1
            if rel_err <= 1e-6:
                n_rel += 1
        except:
            continue

    # Use S_INF if no match found
    S_final = S_min_1sigma if math.isfinite(S_min_1sigma) else S_INF

    return {
        'n_valid':       n_valid,
        'n_1sigma':      n_1sigma,
        'n_abs':         n_abs,
        'n_rel':         n_rel,
        'p_1sigma':      n_1sigma / n_valid if n_valid > 0 else 0,
        'S_min_1sigma':  S_final,
        'has_match':     math.isfinite(S_min_1sigma),
    }

# ===================================================================
# RUN
# ===================================================================

print("=" * 70)
print("  Algorithmic Compressibility of Physical Constants — v2")
print(f"  Seed={SEED}, N={N_TREES:,}, depth={DEPTH}, S_INF={S_INF}")
print(f"  Physical constants: {len(CATEGORIES['physical'])}")
print(f"  Random controls:    {len(CATEGORIES['random'])}")
print(f"  Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

results = {}
for name, (val, err) in TARGETS.items():
    cat = next((c for c, ns in CATEGORIES.items() if name in ns), 'random')
    print(f"  [{cat:12s}] {name:20s} ... ", end='', flush=True)
    res = run_test(val, err)
    results[name] = {'category': cat, 'target': val, 'err': err, **res}
    match_str = "MATCH" if res['has_match'] else "no match -> S_INF"
    print(f"+-1s={res['n_1sigma']:5d}  S_min={res['S_min_1sigma']:.2f}  [{match_str}]")

# ===================================================================
# MANN-WHITNEY U TEST
# ===================================================================

def S_mins(cat):
    return [results[n]['S_min_1sigma'] for n in CATEGORIES[cat]]

Sp = S_mins('physical')
Sm = S_mins('mathematical')
Sr = S_mins('random')

print()
print("=" * 70)
print("  MANN-WHITNEY U TEST")
print("  H0: physical constants ~ random numbers (compressibility)")
print(f"  S_INF = {S_INF} used for targets with no match")
print("=" * 70)

print(f"  Physical     : n={len(Sp)}, mean={np.mean(Sp):.2f}, median={np.median(Sp):.2f}")
print(f"  Mathematical : n={len(Sm)}, mean={np.mean(Sm):.2f}, median={np.median(Sm):.2f}")
print(f"  Random       : n={len(Sr)}, mean={np.mean(Sr):.2f}, median={np.median(Sr):.2f}")
print()

mw_stat, mw_p, mw2_stat, mw2_p = None, None, None, None

if len(Sp) >= 2 and len(Sr) >= 2:
    mw_stat, mw_p = stats.mannwhitneyu(Sp, Sr, alternative='less')
    print(f"  Physical vs Random      : U={mw_stat:.1f}, p={mw_p:.4f}")
    if mw_p < 0.01:
        print(f"  -> SIGNAL: p < 0.01, H0 rejected")
    elif mw_p < 0.05:
        print(f"  -> Weak signal: p < 0.05")
    else:
        print(f"  -> No significant difference (H0 not rejected)")

if len(Sp) >= 2 and len(Sm) >= 2:
    mw2_stat, mw2_p = stats.mannwhitneyu(Sp, Sm, alternative='less')
    print(f"  Physical vs Mathematical: U={mw2_stat:.1f}, p={mw2_p:.4f}")
    if mw2_p < 0.01:
        print(f"  -> SIGNAL: p < 0.01, H0 rejected")
    else:
        print(f"  -> No significant difference (H0 not rejected)")

# ===================================================================
# SUMMARY TABLE
# ===================================================================

print()
print("=" * 70)
print("  SUMMARY TABLE")
print("=" * 70)
print(f"  {'Target':20s}  {'Cat':12s}  {'+-1s':>6}  {'p_emp':>8}  {'S_min':>8}  {'Match':>5}")
print(f"  {'-'*20}  {'-'*12}  {'-'*6}  {'-'*8}  {'-'*8}  {'-'*5}")
for name, res in results.items():
    Smn = f"{res['S_min_1sigma']:.2f}" if res['has_match'] else f"S_INF"
    print(f"  {name:20s}  {res['category']:12s}  {res['n_1sigma']:>6}  "
          f"{res['p_1sigma']:>8.2e}  {Smn:>8}  {'yes' if res['has_match'] else 'no':>5}")

# ===================================================================
# PLOTS
# ===================================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle(
    "Algorithmic Compressibility of Physical Constants — v2\n"
    f"Seed={SEED}, N={N_TREES:,}, depth={DEPTH}, S_INF={S_INF}\n"
    f"S = {W1}*N_op + {W2}*depth + {W3}*N_const + {W4}*sum(log2(1+|c|))",
    fontsize=10)

colors = {'physical': '#E53935', 'mathematical': '#1E88E5', 'random': '#43A047'}
labels = {'physical': 'Physical', 'mathematical': 'Mathematical', 'random': 'Random'}

ax = axes[0]
for cat, col in colors.items():
    vals = S_mins(cat)
    if vals:
        ax.scatter([labels[cat]] * len(vals), vals, color=col, s=60, alpha=0.7, zorder=3)
        ax.scatter([labels[cat]], [np.median(vals)], color=col, s=300,
                   marker='_', linewidths=3, zorder=4)
ax.set_ylabel('S_min')
ax.set_title('S_min by category (line = median)')
ax.grid(True, alpha=0.3)
ax.axhline(y=S_INF, color='gray', linestyle='--', alpha=0.4, label=f'S_INF={S_INF}')

ax = axes[1]
for cat, col in colors.items():
    ps = [results[n]['p_1sigma'] for n in CATEGORIES[cat]]
    nonzero = [p for p in ps if p > 0]
    if nonzero:
        ax.scatter([labels[cat]] * len(nonzero), nonzero, color=col, s=60, alpha=0.7)
ax.set_ylabel('Empirical probability p (matches / N)')
ax.set_title('Empirical probability (non-zero only)')
ax.set_yscale('log')
ax.grid(True, alpha=0.3)

ax = axes[2]
for cat, col in colors.items():
    vals = [v for v in S_mins(cat) if v < S_INF]
    if vals:
        ax.hist(vals, bins=8, color=col, alpha=0.6, label=labels[cat], edgecolor='white')
ax.set_xlabel('S_min (matches only, S_INF excluded)')
ax.set_ylabel('Number of targets')
ax.set_title('S_min distribution (matches only)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/compressibility_v2.png', dpi=150, bbox_inches='tight')
plt.close()

# ===================================================================
# JSON OUTPUT
# ===================================================================

output = {
    'metadata': {
        'title':   'Algorithmic Compressibility of Dimensionless Physical Constants',
        'author':  'Judicael Brindel',
        'orcid':   '0009-0007-4590-9874',
        'version': '2',
        'date':    datetime.now().isoformat(),
        'seed':    SEED,
        'N':       N_TREES,
        'depth':   DEPTH,
        'S_INF':   S_INF,
        'weights': {'W1': W1, 'W2': W2, 'W3': W3, 'W4': W4},
        'grammar': {
            'constants':   list(CONSTANTS.keys()),
            'coeff_range': [-50, 50],
            'denom_range': [1, 20],
            'operations':  ['+', '-', 'x', '/', '^', 'sqrt', 'log', 'exp'],
            'max_depth':   DEPTH,
        },
        'changes_from_v1': [
            'Physical constants: 5 -> 15',
            'Random controls: 20 -> 40',
            'S_INF fixed at 1000.0 (not dynamic)',
        ]
    },
    'results': {
        name: {
            'category':    res['category'],
            'target':      res['target'],
            'n_valid':     res['n_valid'],
            'n_1sigma':    res['n_1sigma'],
            'n_abs':       res['n_abs'],
            'n_rel':       res['n_rel'],
            'p_1sigma':    res['p_1sigma'],
            'S_min_1sigma': res['S_min_1sigma'],
            'has_match':   res['has_match'],
        }
        for name, res in results.items()
    },
    'statistical_tests': {
        'mannwhitney_physical_vs_random': {
            'U': float(mw_stat)  if mw_stat  is not None else None,
            'p': float(mw_p)     if mw_p     is not None else None,
            'n_physical': len(Sp),
            'n_random':   len(Sr),
            'S_INF_used': S_INF,
            'interpretation': (
                'H0 rejected (p < 0.01)' if mw_p is not None and mw_p < 0.01
                else 'Weak signal (p < 0.05)' if mw_p is not None and mw_p < 0.05
                else 'H0 not rejected' if mw_p is not None
                else 'not computed'
            )
        },
        'mannwhitney_physical_vs_mathematical': {
            'U': float(mw2_stat) if mw2_stat is not None else None,
            'p': float(mw2_p)    if mw2_p    is not None else None,
        }
    }
}

with open('/mnt/user-data/outputs/compressibility_results_v2.json', 'w') as f:
    json.dump(output, f, indent=2)

print()
print("  Output files:")
print("  - compressibility_v2.png")
print("  - compressibility_results_v2.json")
print("  - compressibility_v2.py (this script)")
print(f"  End: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)
