"""Generate src/hades/_generated.py with sympy.

The first-order fluid/gravity metric, its derivatives, the bulk Ricci scalar, the invariant
R_mn R^mn and the marginally-trapped-surface residual are derived symbolically here and written out as plain
numpy code, so the package itself does not need sympy.  Run from the repository root:

    python tools/generate_symbolic.py
"""
from pathlib import Path
import sympy as sp
from sympy.printing.numpy import NumPyPrinter

NAMES = ("A", "eps", "B", "theta", "shear", "acc", "R")
SUF1 = ("", "_t", "_r", "_p")
SUF2 = SUF1 + ("_tt", "_tr", "_tp", "_rr", "_rp", "_pp")
COMPS = ("gtt", "gtr", "grr", "gO")


def derive():
    t, r, rho, th = sp.symbols("t r rho theta_angle")
    nlo = sp.Symbol("nlo")
    fn = {n: sp.Function(n)(t, r) for n in NAMES}
    A, E, B, Th, S, ac, R = [fn[n] for n in NAMES]
    b = E ** sp.Rational(-1, 4)
    x = b * rho
    Fx = (sp.log((1 + x) ** 2 * (1 + x ** 2) / x ** 4) - 2 * sp.atan(x) + sp.pi) / 4
    W = b * Fx * S
    comp = {"gtt": -A ** 2 * rho ** 2 + E * A ** 2 / rho ** 2 + nlo * sp.Rational(2, 3) * rho * A ** 2 * Th,
            "gtr": nlo * rho * A * ac,
            "grr": rho ** 2 * B ** 2 * (1 + nlo * sp.Rational(4, 3) * W),
            "gO": rho ** 2 * R ** 2 * (1 - nlo * sp.Rational(2, 3) * W)}
    reps, scal = {}, []
    for n in NAMES:
        syms = [sp.Symbol(n + s) for s in ("", "_t", "_r", "_tt", "_tr", "_rr")]
        for d, s in zip([(), (t,), (r,), (t, t), (t, r), (r, r)], syms):
            reps[sp.diff(fn[n], *d) if d else fn[n]] = s
        scal += syms
    order = sorted(reps, key=lambda e: -len(e.variables) if isinstance(e, sp.Derivative) else 0)

    def tosym(e):
        for k in order:
            e = e.xreplace({k: reps[k]})
        return e
    d1 = [(), (t,), (r,), (rho,)]
    d2 = d1 + [(t, t), (t, r), (t, rho), (r, r), (r, rho), (rho, rho)]
    out1 = [tosym(sp.diff(comp[c], *d) if d else comp[c]) for c in COMPS for d in d1]
    out2 = [tosym(sp.diff(comp[c], *d) if d else comp[c]) for c in COMPS for d in d2]
    margs = [sp.Symbol("rho"), nlo] + scal

    # general ansatz with free functions: Ricci scalar and MOTS residual
    g = {n: sp.Function(n)(t, r, rho) for n in COMPS}
    Af = sp.Function("A")(t, r)
    X = [t, r, rho, th, sp.Symbol("phi")]
    G = sp.Matrix([[g["gtt"], g["gtr"], Af, 0, 0], [g["gtr"], g["grr"], 0, 0, 0], [Af, 0, 0, 0, 0],
                   [0, 0, 0, g["gO"], 0], [0, 0, 0, 0, g["gO"] * sp.sin(th) ** 2]])
    Gi = sp.zeros(5, 5)
    Gi[0, 2] = Gi[2, 0] = 1 / Af
    Gi[1, 1] = 1 / g["grr"]
    Gi[1, 2] = Gi[2, 1] = -g["gtr"] / (Af * g["grr"])
    Gi[2, 2] = (g["gtr"] ** 2 - g["gtt"] * g["grr"]) / (Af ** 2 * g["grr"])
    Gi[3, 3] = 1 / g["gO"]
    Gi[4, 4] = 1 / (g["gO"] * sp.sin(th) ** 2)
    assert sp.simplify(G * Gi - sp.eye(5)) == sp.zeros(5, 5)
    chr_ = [[[sum(Gi[a, d] * (sp.diff(G[d, b_], X[c]) + sp.diff(G[d, c], X[b_]) - sp.diff(G[b_, c], X[d])) for d in range(5)) / 2
              for c in range(5)] for b_ in range(5)] for a in range(5)]
    Ric = sp.zeros(5, 5)
    for i in range(5):
        for j in range(i, 5):
            Ric[i, j] = sum(sp.diff(chr_[a][i][j], X[a]) - sp.diff(chr_[a][i][a], X[j]) for a in range(5)) \
                + sum(chr_[a][a][d] * chr_[d][i][j] - chr_[a][j][d] * chr_[d][i][a] for a in range(5) for d in range(5))
            Ric[j, i] = Ric[i, j]
    Rs = sum(Gi[i, j] * Ric[i, j] for i in range(5) for j in range(5))
    Rmix = Gi * Ric                           # R^m_n
    R2 = sum(Rmix[i, j] * Rmix[j, i] for i in range(5) for j in range(5))
    # MOTS of the surface {t = const, rho = sigma(r)}: l = dt + beta (drho - sigma' dr), beta from the
    # null condition; Theta = q^{AB} nabla_A l_B with q the projector orthogonal to l and k = dt
    sig = sp.Function("sigma")(r)
    n1 = sp.Matrix([1, 0, 0, 0, 0]); n2 = sp.Matrix([0, -sp.diff(sig, r), 1, 0, 0])
    beta = -2 * (n1.T * Gi * n2)[0] / (n2.T * Gi * n2)[0]
    l = n1 + beta * n2
    lup = Gi * l; kup = Gi * n1
    q = Gi + (lup * kup.T + kup * lup.T) / (-(l.T * kup)[0])
    nab = sp.Matrix(5, 5, lambda a, b_: sp.diff(l[b_], X[a]) - sum(chr_[c][a][b_] * l[c] for c in range(5)))
    Theta = sum(q[a, b_] * nab[a, b_] for a in range(5) for b_ in range(5))
    S1, S2 = sp.symbols("S1 S2")
    Theta = Theta.xreplace({sp.diff(sig, r, 2): S2}).xreplace({sp.diff(sig, r): S1})
    greps = {}
    for n in g:
        for d in d2:
            greps[sp.diff(g[n], *d) if d else g[n]] = sp.Symbol(n + ("_" + "".join("p" if v == rho else str(v) for v in d) if d else ""))
    for d in [(), (t,), (r,), (t, t), (t, r), (r, r)]:
        greps[sp.diff(Af, *d) if d else Af] = sp.Symbol("A" + ("_" + "".join(str(v) for v in d) if d else ""))
    gorder = sorted(greps, key=lambda e: -len(e.variables) if isinstance(e, sp.Derivative) else 0)

    def gsym(e):
        for k in gorder:
            e = e.xreplace({k: greps[k]})
        return e.subs(th, sp.pi / 2)
    Rs = gsym(Rs)
    R2 = gsym(R2)
    Theta = gsym(Theta)
    res = Theta / sp.diff(Theta, S2)          # unit coefficient of sigma''
    gargs = [sp.Symbol(n + s) for n in COMPS for s in SUF2]
    aargs = [sp.Symbol("A" + s) for s in ("", "_t", "_r", "_tt", "_tr", "_rr")]
    # derivatives of the residual with respect to sigma (through the rho dependence of the metric,
    # the surface being at rho = sigma) and sigma', for the Newton iterations
    d0 = 0
    for n in COMPS:
        for s, sp_ in (("", "_p"), ("_t", "_tp"), ("_r", "_rp"), ("_p", "_pp")):
            d0 += sp.diff(res, sp.Symbol(n + s)) * sp.Symbol(n + sp_)
    return dict(metric1=(margs, out1), metric2=(margs, out2), ricci=(gargs + aargs, [Rs]),
                mots=(gargs + aargs + [S1, S2], [res]), mots_jac=(gargs + aargs + [S1, S2], [res, d0, sp.diff(res, S1)]),
                ricci_squared=(gargs + aargs, [R2]))


def emit(name, args, exprs, doc):
    pr = NumPyPrinter({"fully_qualified_modules": False})
    repl, red = sp.cse(exprs, symbols=sp.numbered_symbols("_x"), optimizations="basic")
    lines = ["def %s(%s):" % (name, ", ".join(str(a) for a in args)), '    """%s"""' % doc]
    lines += ["    %s = %s" % (s, pr.doprint(e)) for s, e in repl]
    if len(red) == 1:
        lines.append("    return " + pr.doprint(red[0]))
    else:
        lines.append("    return (" + ",\n            ".join(pr.doprint(e) for e in red) + ")")
    return "\n".join(lines)


if __name__ == "__main__":
    d = derive()
    docs = dict(
        metric1="g_tt, g_tr, g_rr, g_Omega, each followed by its t, r and rho derivatives (16 values).",
        metric2="As metric1 with the second derivatives tt, tr, t-rho, rr, r-rho, rho-rho as well (40 values).",
        ricci="Ricci scalar of ds^2 = 2A dt drho + g_tt dt^2 + 2 g_tr dt dr + g_rr dr^2 + g_Omega dOmega^2.",
        mots="Expansion of the outgoing null normal of {t = const, rho = sigma(r)}, normalised to a unit coefficient "
             "of sigma'' (S1 = sigma', S2 = sigma'').",
        mots_jac="The residual `mots` and its derivatives with respect to sigma (the metric being evaluated at "
                 "rho = sigma) and sigma'.",
        ricci_squared="R_mn R^mn of the same metric.")
    src = ['"""Generated by tools/generate_symbolic.py -- do not edit by hand."""',
           "from numpy import arctan, log, pi, sqrt  # noqa: F401", ""]
    for name, (args, exprs) in d.items():
        src += ["", emit(name, args, exprs, docs[name]), ""]
    out = Path(__file__).resolve().parent.parent / "src" / "hades" / "_generated.py"
    out.write_text("\n".join(src))
    print("wrote", out, "(%d kB)" % (out.stat().st_size // 1000))
