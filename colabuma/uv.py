"""TD-DFT による励起状態と UV-vis 吸収スペクトル（ColabDFT UV）。

基底状態の DFT（dft.single_point）のあとに、同じ mf で TD-DFT（または TDA）を解き、励起エネルギー・振動子強度・
主な遷移を求める。スペクトルは GaussView と同じ式（エネルギーのガウス関数、幅は 1/e での半値幅 σ）で描く。
溶媒（SMD・PCM）があれば、励起は非平衡の溶媒和（溶媒の光学的な誘電率）で計算する（gpu4pyscf の既定）。
"""
import numpy as np

from .ui import ColabUMAError, warn

TD_METHODS = ["TDDFT", "TDA"]
EV_NM = 1239.841984  # eV × nm
EV_CM = 8065.543937  # cm^-1 / eV
EPS_FACTOR = 1.3062974e8  # GaussView の式の係数（ε は L mol^-1 cm^-1、σ は cm^-1）
COEF_MIN = 0.1  # 表示する遷移の係数の下限（Gaussian と同じ）
MAX_STATES = 100
SPIN_NAMES = {1: "Singlet", 2: "Doublet", 3: "Triplet", 4: "Quartet", 5: "Quintet", 6: "Sextet", 7: "Septet"}


def check_form(nstates, td_method, sigma_ev, wl_min, wl_max):
    if td_method not in TD_METHODS:
        raise ColabUMAError(f"The method \"{td_method}\" is not supported.", f"Choose one of {', '.join(TD_METHODS)}.",
                            ja=f"「{td_method}」には対応していません。", ja_hint=f"{', '.join(TD_METHODS)} から選んでください。")
    if not 1 <= int(nstates) <= MAX_STATES:
        raise ColabUMAError(f"The number of excited states must be between 1 and {MAX_STATES}.",
                            "20 states usually cover the UV-vis range of a medium-sized molecule.",
                            ja=f"励起状態の数は1〜{MAX_STATES}にしてください。",
                            ja_hint="中くらいの大きさの分子なら、20 個で UV-vis の範囲をおおよそ覆えます。")
    if not sigma_ev > 0:
        raise ColabUMAError("The peak width must be positive.", "GaussView's default is 0.4 eV.",
                            ja="ピークの幅は正の値にしてください。", ja_hint="GaussView の既定値は 0.4 eV です。")
    if not 0 < wl_min < wl_max:
        raise ColabUMAError("The wavelength range is not valid.", "Give a minimum below the maximum, e.g. 200 and 800 nm.",
                            ja="波長の範囲が正しくありません。", ja_hint="最小を最大より小さくしてください（例：200 と 800 nm）。")


def _np(a):
    return np.asarray(a.get() if hasattr(a, "get") else a)


def _transitions(xy, mo_occ, unrestricted):
    """各状態の主な遷移 [(占有軌道の番号, 空軌道の番号, 係数, 向き "->" か "<-", スピン "" / "A" / "B"), ...]。

    軌道の番号は 1 始まり（Gaussian と同じ）。RKS の係数は Gaussian と同じく、純粋な1電子遷移で 0.707。
    """
    out = []
    for x, y in xy:
        rows = []
        if unrestricted:
            for spin, xs, ys, occ in (("A", x[0], y[0] if not np.isscalar(y) else 0, mo_occ[0]),
                                      ("B", x[1], y[1] if not np.isscalar(y) else 0, mo_occ[1])):
                nocc = int((np.asarray(occ) > 0).sum())
                rows += _rows(_np(xs), ys, nocc, spin)
        else:
            nocc = int((np.asarray(mo_occ) > 0).sum())
            rows += _rows(_np(x), y, nocc, "")
        rows.sort(key=lambda r: -abs(r[2]))
        out.append(rows)
    return out


def _rows(x, y, nocc, spin):
    rows = []
    for (i, a) in zip(*np.nonzero(np.abs(x) >= COEF_MIN)):
        rows.append((int(i) + 1, nocc + int(a) + 1, float(x[i, a]), "->", spin))
    if not np.isscalar(y):
        y = _np(y)
        if y.ndim == 2:
            for (i, a) in zip(*np.nonzero(np.abs(y) >= COEF_MIN)):
                rows.append((int(i) + 1, nocc + int(a) + 1, float(y[i, a]), "<-", spin))
    return rows


def make_post(nstates, td_method):
    """dft.run の post に渡す関数。SCF のあとに TD-DFT を解いて結果の dict を返す。"""
    def post(mf):
        import time

        t0 = time.time()
        print(f"{td_method}: solving for {nstates} excited states…")
        try:
            td = mf.TDA() if td_method == "TDA" else mf.TDDFT()
            td.nstates = int(nstates)
            td.kernel()
            e = _np(td.e).ravel()
            f = _np(td.oscillator_strength(gauge="length")).ravel()
        except Exception as ex:
            if "memory" in f"{type(ex).__name__} {ex}".lower():
                raise
            raise ColabUMAError(f"{td_method} failed ({type(ex).__name__}: {str(ex)[:200]}).",
                                "Try TDA, fewer states, the gas phase or another functional.",
                                ja=f"{td_method} の計算に失敗しました。",
                                ja_hint="TDA にする、状態の数を減らす、気相にする、汎関数を変える、などを試してください。") from None
        conv = td.converged
        conv = np.ones(len(e), dtype=bool) if conv is None else np.asarray(_np(conv), dtype=bool).ravel()
        mo_occ = _np(mf.mo_occ)
        unrestricted = mo_occ.ndim == 2
        return {"method": td_method, "e_ha": e, "f": f, "converged": conv,
                "transitions": _transitions(td.xy, mo_occ, unrestricted), "unrestricted": unrestricted,
                "seconds": time.time() - t0}
    return post


def spectrum(e_ev, f, sigma_ev, wl_min, wl_max, n=1200):
    """GaussView と同じ式の吸収スペクトル。(波長 nm, ε L mol^-1 cm^-1) を返す。"""
    nu = np.linspace(1e7 / wl_max, 1e7 / wl_min, n)  # cm^-1
    sigma = sigma_ev * EV_CM
    eps = np.zeros_like(nu)
    for ei, fi in zip(e_ev, f):
        eps += EPS_FACTOR * fi / sigma * np.exp(-((nu - ei * EV_CM) / sigma) ** 2)
    return (1e7 / nu)[::-1], eps[::-1]


def report(point, atoms, charge, multiplicity, method_text, sigma_ev, wl_min, wl_max):
    """表と図を表示し、(files, log) を返す。point は dft.run の1構造分の結果（"post" に TD の結果）。"""
    import matplotlib.pyplot as plt
    import pandas as pd
    from IPython.display import display

    from . import gaussian

    td = point["post"]
    e_ev = td["e_ha"] * 27.211386245988
    nm = EV_NM / e_ev
    f = td["f"]
    label = "Singlet" if not td["unrestricted"] else SPIN_NAMES.get(int(multiplicity), f"{(int(multiplicity) - 1) / 2:.1f}")

    def trans_text(rows, k=3):
        return "; ".join(f"{i}{s} {d} {a}{s} ({c:+.3f})" for i, a, c, d, s in rows[:k])

    states = pd.DataFrame([{"State": n + 1, "E (eV)": round(float(e_ev[n]), 4), "λ (nm)": round(float(nm[n]), 1),
                            "f": round(float(f[n]), 4), "Converged": "yes" if td["converged"][n] else "no",
                            "Main transitions (coefficient)": trans_text(td["transitions"][n])}
                           for n in range(len(e_ev))])
    print(f"Excited states ({td['method']}, {method_text}; orbital numbers from 1, HOMO = number of occupied orbitals):")
    display(states.style.hide(axis="index"))
    if not td["converged"].all():
        warn(f"{int((~td['converged']).sum())} excited state(s) did not converge. Their energies are not reliable.")

    wl, eps = spectrum(e_ev, f, sigma_ev, wl_min, wl_max)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(wl, eps, color="#1f77b4")
    ax.set_xlim(wl_min, wl_max)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("ε (L mol⁻¹ cm⁻¹)")
    ax.set_title(f"UV-vis ({td['method']}, σ = {sigma_ev} eV)")
    ax2 = ax.twinx()
    inside = (nm >= wl_min) & (nm <= wl_max)
    ax2.vlines(nm[inside], 0, f[inside], color="#d62728", lw=1.5)
    ax2.set_ylabel("Oscillator strength f", color="#d62728")
    ax2.set_ylim(0, max(float(f.max()) * 1.15, 0.01) if len(f) else 1)
    ax.set_ylim(0, max(float(eps.max()) * 1.15, 1.0))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()
    if len(nm) and nm.min() > wl_min:
        warn(f"The highest computed state is at {nm.min():.0f} nm, so the spectrum below that is missing.",
             "Increase the number of excited states to cover shorter wavelengths.")
    bright = [n for n in np.argsort(-f)[:3] if f[n] > 0.01]
    if bright:
        print("Strongest bands: " + ", ".join(f"state {n + 1} {nm[n]:.0f} nm (f = {f[n]:.3f})" for n in bright))

    files = {
        "uv_states.csv": states.to_csv(index=False),
        "uv_spectrum.csv": pd.DataFrame({"wavelength_nm": np.round(wl, 3), "epsilon_L_mol-1_cm-1": np.round(eps, 3)}
                                        ).to_csv(index=False),
        "uv.log": gaussian.td_log(atoms, point["energy"], e_ev, f, td["transitions"], label, multiplicity, charge,
                                  method_text, td["method"]),
    }
    log = [f"[Excited states] {td['method']} ({method_text}), {len(e_ev)} states, {td['seconds']:.1f} s",
           f"Spectrum: Gaussian broadening, sigma (half width at 1/e) = {sigma_ev} eV, as in GaussView",
           f"{'state':>5s} {'E_eV':>9s} {'nm':>9s} {'f':>8s}  transitions"]
    log += [f"{n + 1:5d} {e_ev[n]:9.4f} {nm[n]:9.2f} {f[n]:8.4f}  {trans_text(td['transitions'][n], 6)}"
            + ("" if td["converged"][n] else "  (NOT converged)") for n in range(len(e_ev))]
    log.append("")
    return files, log
