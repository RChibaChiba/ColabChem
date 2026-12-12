"""Fukui 関数と概念 DFT の指標：同じ構造で N, N+1, N−1 電子の DFT を計算し、電子密度の差から求める。

  f⁺(r) = ρ_{N+1}(r) − ρ_N(r)   求核剤に攻撃されやすいところ（求電子的な部位）
  f⁻(r) = ρ_N(r) − ρ_{N−1}(r)   求電子剤に攻撃されやすいところ（求核的な部位）
  f⁰(r) = (f⁺ + f⁻)/2          ラジカルに攻撃されやすいところ
  Δf(r) = f⁺ − f⁻              二重記述子。正なら求電子的、負なら求核的

原子ごとの値（condensed Fukui）は Hirshfeld の電子数の差から求める。Hirshfeld の重みに使う自由原子の密度は、
同じ基底関数で計算した球対称平均の原子（PySCF の atom_hf。初期推定の「atom」と同じ）を使う。
N 電子の状態の Hirshfeld の電荷と、それを補正した CM5 の電荷も出す。
3つの電子状態は同じ構造で計算する（垂直）ので、全体の指標も垂直イオン化エネルギー・垂直電子親和力から求める。
"""
import numpy as np

from . import dft
from .esp import GRID_SPACING, MARGIN, _batches, cube_text, downsample, electron_density, grid_quality, make_grid
from .ui import ColabUMAError, ProgressDisplay, bar_row, ok, warn

EV_PER_HARTREE = 27.211386245988

MAX_POINTS = 500_000  # 3D表示用の格子の点の数の上限。超えるなら格子を粗くする
DISPLAY_POINTS = 80_000  # 3D表示に渡す1つの関数あたりの点の数
DISPLAY_CUTOFF = 1e-4  # 3D表示に渡す値で、これより小さいものは 0 にする（ページを軽くする）
GRID_LEVEL = 3  # Hirshfeld の積分に使う PySCF の DFT 格子の細かさ
RADIAL_POINTS = 600  # 自由原子の密度の動径方向の点の数
R_MIN, R_MAX = 1e-5, 30.0  # 自由原子の密度を求める範囲（Bohr）。これより外は 0
POSITIVE_COLOR = "#2ca02c"  # 正の等値面（緑）
NEGATIVE_COLOR = "#9467bd"  # 負の等値面（紫）
SUM_TOLERANCE = 0.05  # f⁺・f⁻ の合計が 1 からこれ以上ずれたら注意する

FUNCTIONS = {"f-": "f⁻ (electrophilic attack)", "f+": "f⁺ (nucleophilic attack)",
             "f0": "f⁰ (radical attack)", "dual": "Δf dual descriptor"}
VIEW_ALIASES = {"f−": "f-", "f⁻": "f-", "f⁺": "f+", "f⁰": "f0", "Δf": "dual"}


def ion_multiplicities(multiplicity, cation_multiplicity=0, anion_multiplicity=0):
    """N−1（カチオン側）と N+1（アニオン側）の多重度。0 なら自動：閉殻なら 2、開殻なら1つ低いほう（多重度−1）。"""
    auto = multiplicity - 1 if multiplicity > 1 else 2
    return (int(cation_multiplicity) or auto), (int(anion_multiplicity) or auto)


def parse_view(text):
    key = text.split(" ")[0].strip()
    key = VIEW_ALIASES.get(key, key)
    if key not in FUNCTIONS:
        raise ColabUMAError(f"The function to show \"{text}\" is not supported.", f"Choose one of {', '.join(FUNCTIONS)}.",
                            ja=f"表示する関数「{text}」には対応していません。", ja_hint=f"{', '.join(FUNCTIONS)} から選んでください。")
    return key


def check_form(isovalue, quality, view, cation_multiplicity, anion_multiplicity):
    if isovalue <= 0 or isovalue > 0.1:
        raise ColabUMAError("The isovalue must be greater than 0 and at most 0.1.", "Common values are 0.003–0.01 (e/Bohr³).",
                            ja="等値面の値は 0 より大きく 0.1 以下にしてください。",
                            ja_hint="よく使うのは 0.003〜0.01（e/Bohr³）です。")
    for m in (cation_multiplicity, anion_multiplicity):
        if m < 0:
            raise ColabUMAError("The multiplicity of the N−1 and N+1 states must be 0 (automatic) or more.",
                                "0 chooses it automatically.",
                                ja="N−1・N+1 の多重度は 0（自動）以上にしてください。", ja_hint="0 にすると自動で決めます。")
    grid_quality(quality)
    return parse_view(view)


def states(atoms, charge, multiplicity, cation_multiplicity=0, anion_multiplicity=0):
    """[(名前, 電荷, 多重度), ...]。N, N+1, N−1 の順。電荷と多重度の組み合わせも確かめる。"""
    from .structure import check_charge_multiplicity

    m_cat, m_an = ion_multiplicities(multiplicity, cation_multiplicity, anion_multiplicity)
    out = [("N", int(charge), int(multiplicity)), ("N+1", int(charge) - 1, m_an), ("N-1", int(charge) + 1, m_cat)]
    for _, q, m in out:
        check_charge_multiplicity(atoms.numbers, q, m)
    if int(atoms.numbers.sum()) - int(charge) <= 1:
        raise ColabUMAError("The N−1 state has no electrons.", "Fukui functions need at least 2 electrons.",
                            ja="N−1 の状態に電子がありません。", ja_hint="Fukui 関数には電子が 2 個以上いります。")
    return out


def run(atoms, charge, multiplicity, functional, basis, cation_multiplicity=0, anion_multiplicity=0):
    """N, N+1, N−1 の一点計算。{"N": 結果, "N+1": 結果, "N-1": 結果, "functional", "basis", "backend"} を返す。"""
    res = {}
    for name, q, m in states(atoms, charge, multiplicity, cation_multiplicity, anion_multiplicity):
        print(f"--- {name} electrons: charge {q:+d}, multiplicity {m} ---")
        r = dft.run([(name, atoms)], q, m, functional, basis, keep_density=True, keep_orbitals=True)
        p = r["points"][0]
        p.update(charge=q, multiplicity=m)
        res[name] = p
        res.update(functional=r["functional"], basis=r["basis"], backend=r["backend"])
    not_conv = [k for k in ("N", "N+1", "N-1") if not res[k]["converged"]]
    if not_conv:
        warn(f"The SCF of {', '.join(not_conv)} did not converge. The Fukui functions are not reliable.")
    return res


# --- Hirshfeld ---
def _atom_mol(mol, ia):
    """atom_hf と同じ作り方の、ia 番目の原子だけの Mole（基底関数の並びを atom_hf の mo_coeff と揃える）。"""
    atm = mol.copy(deep=False)
    atm.charge = 0
    atm.symmetry = False
    atm.cart = False
    atm._atom = [mol._atom[ia]]
    atm._atm = mol._atm[ia:ia + 1]
    atm._bas = mol._bas[mol._bas[:, 0] == ia].copy()
    atm._ecpbas = mol._ecpbas[mol._ecpbas[:, 0] == ia].copy()
    atm._bas[:, 0] = 0
    atm._ecpbas[:, 0] = 0
    atm.spin = atm.nelectron % 2
    return atm


def free_atom_densities(mol):
    """元素ごとの球対称な自由原子の密度の動径分布。{元素: (r, ln ρ)} を返す（r は Bohr）。"""
    from pyscf.scf import atom_hf

    results = atom_hf.get_atm_nrhf(mol)
    r = np.geomspace(R_MIN, R_MAX, RADIAL_POINTS)
    # 球対称なので1方向でよいが、念のため6方向で平均する
    dirs = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, -1, 0], [0, 1, -1]], float)
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    profiles = {}
    for ia, a in enumerate(mol._atom):
        element = a[0]
        if element in profiles:
            continue
        _, _, c, occ = results[element]
        atm = _atom_mol(mol, ia)
        dm = (c * occ) @ c.T
        center = atm.atom_coord(0)
        coords = (center[None, None, :] + r[None, :, None] * dirs[:, None, :]).reshape(-1, 3)
        ao = atm.eval_gto("GTOval_sph", coords)
        rho = np.einsum("pi,pi->p", ao @ dm, ao).reshape(len(dirs), len(r)).mean(axis=0)
        profiles[element] = (r, np.log(np.maximum(rho, 1e-300)))
    return profiles


def _promolecule_weights(mol, profiles, coords):
    """格子点ごとの各原子の自由原子の密度（点 × 原子）。"""
    out = np.empty((len(coords), mol.natm))
    for ia, a in enumerate(mol._atom):
        r_tab, lnrho = profiles[a[0]]
        d = np.linalg.norm(coords - mol.atom_coord(ia), axis=1)
        v = np.exp(np.interp(np.clip(d, R_MIN, None), r_tab, lnrho))
        v[d > R_MAX] = 0.0
        out[:, ia] = v
    return out


def hirshfeld_populations(mol, dms, on_progress=None):
    """dms（[密度行列, ...]）それぞれの Hirshfeld の原子ごとの電子数。(状態 × 原子) の配列と、全電子数を返す。"""
    from pyscf.dft import gen_grid, numint

    grids = gen_grid.Grids(mol)
    grids.level = GRID_LEVEL
    grids.build(with_non0tab=False)
    profiles = free_atom_densities(mol)
    dm_stack = np.concatenate(dms, axis=1)  # nao × (状態の数 × nao)
    nao, ns = mol.nao, len(dms)
    pops = np.zeros((ns, mol.natm))
    totals = np.zeros(ns)
    batches = _batches(len(grids.weights), 4000)
    for k, (p0, p1) in enumerate(batches):
        coords, w = grids.coords[p0:p1], grids.weights[p0:p1]
        ao = numint.eval_ao(mol, coords, deriv=0)
        rho = np.einsum("pki,pi->kp", (ao @ dm_stack).reshape(len(coords), ns, nao), ao)  # 状態 × 点
        pro = _promolecule_weights(mol, profiles, coords)
        share = pro / np.maximum(pro.sum(axis=1, keepdims=True), 1e-300)
        pops += (rho * w) @ share
        totals += rho @ w
        if on_progress:
            on_progress((k + 1) / len(batches))
    return pops, totals


# --- CM5（Marenich, Jerome, Cramer, Truhlar, J. Chem. Theory Comput. 8, 527 (2012)）---
# パラメータは CM5PAC の値（cclib の cclib/method/cm5.py、BSD-3-Clause から写した）。CM5PAC と同じく拡張した D_Z を使う
CM5_ALPHA = 2.474  # Å⁻¹
CM5_PAIR = {(1, 6): 0.0502, (1, 7): 0.1747, (1, 8): 0.1671, (6, 7): 0.0556, (6, 8): 0.0234, (7, 8): -0.0346}
CM5_D = {1: 0.0056, 2: -0.1543, 4: 0.0333, 5: -0.1030, 6: -0.0446, 7: -0.1072, 8: -0.0802, 9: -0.0629, 10: -0.1088,
         11: 0.0184, 13: -0.0726, 14: -0.0790, 15: -0.0756, 16: -0.0565, 17: -0.0444, 18: -0.0767, 19: 0.0130,
         31: -0.0512, 32: -0.0557, 33: -0.0533, 34: -0.0399, 35: -0.0313, 36: -0.0541, 37: 0.0092, 49: -0.0361,
         50: -0.0393, 51: -0.0376, 52: -0.0281, 53: -0.0220, 54: -0.0381, 55: 0.0065, 81: -0.0255, 82: -0.0277,
         83: -0.0265, 84: -0.0198, 85: -0.0155, 86: -0.0269}  # 書いていない元素（遷移金属など）は 0
# 原子半径（Å）。Mantina, Valero, Cramer, Truhlar（CRC Handbook 91st ed.）。添字は原子番号
CM5_RADII = np.array([
    0.0, 0.32, 0.37,
    1.30, 0.99, 0.84, 0.75, 0.71, 0.64, 0.60, 0.62,
    1.60, 1.40, 1.24, 1.14, 1.09, 1.04, 1.00, 1.01,
    2.00, 1.74, 1.59, 1.48, 1.44, 1.30, 1.29, 1.24, 1.18, 1.17, 1.22, 1.20, 1.23, 1.20, 1.20, 1.18, 1.17, 1.24,
    2.15, 1.90, 1.78, 1.64, 1.56, 1.46, 1.38, 1.36, 1.34, 1.30, 1.36, 1.40, 1.42, 1.40, 1.40, 1.37, 1.32, 1.36,
    2.38, 2.06,
    1.94, 1.84, 1.90, 1.73, 1.86, 1.85, 1.83, 1.82, 1.81, 1.80, 1.79, 1.77, 1.77, 1.78, 1.74,
    1.64, 1.58, 1.50, 1.41, 1.36, 1.32, 1.30, 1.64, 1.88, 1.48, 1.45, 1.50, 1.42, 1.47, 1.46])


def _cm5_t(zi, zj):
    if (zi, zj) in CM5_PAIR:
        return CM5_PAIR[(zi, zj)]
    if (zj, zi) in CM5_PAIR:
        return -CM5_PAIR[(zj, zi)]
    return CM5_D.get(zi, 0.0) - CM5_D.get(zj, 0.0)


def cm5_correction(numbers, positions):
    """CM5 の電荷 = Hirshfeld の電荷 + この補正。補正は構造だけで決まる（positions は Å）。"""
    n = len(numbers)
    corr = np.zeros(n)
    for i in range(n):
        for j in range(n):
            if i != j:
                r = np.linalg.norm(positions[i] - positions[j])
                b = np.exp(-CM5_ALPHA * (r - CM5_RADII[numbers[i]] - CM5_RADII[numbers[j]]))
                corr[i] += _cm5_t(int(numbers[i]), int(numbers[j])) * b
    return corr


def compute(res, atoms, isovalue, quality):
    """run() の結果から、原子ごとの Fukui 関数と、3D 表示・cube 用の格子上の Fukui 関数を計算する。"""
    n, plus, minus = res["N"], res["N+1"], res["N-1"]
    mol = n["mol"]
    dms = [n["dm"], plus["dm"], minus["dm"]]

    progress = ProgressDisplay()
    rows = lambda h, g: [bar_row("Hirshfeld", h, f"{h * 100:.0f}%"), bar_row("Grid", g, f"{g * 100:.0f}%")]
    progress.show(rows(0.0, 0.0), force=True)
    try:
        pops, totals = hirshfeld_populations(mol, dms, lambda f: progress.show(rows(f, 0.0)))
    except MemoryError:
        raise ColabUMAError("The Hirshfeld analysis ran out of memory.", "Use a smaller basis set (def2-SVP).",
                            ja="Hirshfeld の解析でメモリが足りません。", ja_hint="基底関数を小さく（def2-SVP）してください。") from None
    z = mol.atom_charges()  # ECP の元素は有効核電荷
    expected = [mol.nelectron, mol.nelectron + 1, mol.nelectron - 1]
    for name, t, e in zip(("N", "N+1", "N-1"), totals, expected):
        if abs(t - e) > 0.01:
            warn(f"The integrated number of electrons of {name} is {t:.4f} (expected {e}).",
                 "The integration grid may be too coarse for this molecule.")
    q = {name: z - p for name, p in zip(("N", "N+1", "N-1"), pops)}
    f_plus = q["N"] - q["N+1"]
    f_minus = q["N-1"] - q["N"]
    condensed = {"f+": f_plus, "f-": f_minus, "f0": (f_plus + f_minus) / 2, "dual": f_plus - f_minus,
                 "q": q["N"], "q+": q["N+1"], "q-": q["N-1"],
                 "cm5": q["N"] + cm5_correction(atoms.numbers, atoms.positions)}
    for key, s in (("f+", f_plus.sum()), ("f-", f_minus.sum())):
        if abs(s - 1) > SUM_TOLERANCE:
            warn(f"The atomic {FUNCTIONS[key].split(' ')[0]} values add up to {s:.3f}, not 1.", "Check the integration grid.")

    # 格子上の Fukui 関数（3D 表示と cube）
    quality = grid_quality(quality)
    grid = make_grid(mol.atom_coords(), GRID_SPACING[quality], MAX_POINTS, MARGIN)
    coords = grid.coords()
    try:
        d_plus = electron_density(mol, plus["dm"] - n["dm"], coords, lambda f: progress.show(rows(1.0, f / 2)))
        d_minus = electron_density(mol, n["dm"] - minus["dm"], coords, lambda f: progress.show(rows(1.0, 0.5 + f / 2)))
    except MemoryError:
        raise ColabUMAError("The grid calculation ran out of memory.", "Set the grid quality to coarse.",
                            ja="格子の計算でメモリが足りません。", ja_hint="格子の細かさを「coarse」にしてください。") from None
    fields = {"f+": d_plus, "f-": d_minus, "f0": (d_plus + d_minus) / 2, "dual": d_plus - d_minus}
    progress.show(rows(1.0, 1.0), force=True)
    print(f"Grid: {grid.shape[0]}×{grid.shape[1]}×{grid.shape[2]} ({grid.size:,} points, spacing {grid.spacing:.3f} Bohr)")
    ok("Fukui functions computed.")
    return {"res": res, "condensed": condensed, "fields": fields, "grid": grid, "isovalue": isovalue,
            "totals": totals, "atoms": atoms, "numbers": atoms.numbers.copy(), "atom_coords": mol.atom_coords()}


def global_indices(res):
    """垂直 IP・EA と、そこから求める化学ポテンシャル μ、硬さ η、求電子性指数 ω（eV）。HOMO・LUMO も入れる。"""
    e_n, e_plus, e_minus = (res[k]["energy"] for k in ("N", "N+1", "N-1"))
    ip = (e_minus - e_n) * EV_PER_HARTREE
    ea = (e_n - e_plus) * EV_PER_HARTREE
    mu = -(ip + ea) / 2
    eta = ip - ea
    out = {"IP": ip, "EA": ea, "mu": mu, "eta": eta, "omega": mu ** 2 / (2 * eta) if eta > 0 else float("nan")}
    from .mo import gaps

    g = gaps(res["N"])
    if len(g) == 1:  # 閉殻のときだけ（開殻は α・β で分かれる）
        out.update(HOMO=g[0][1], LUMO=g[0][2])
    return out


def table(result, ions=True):
    """原子ごとの電荷と Fukui 関数の表。ions なら N+1・N−1 の Hirshfeld の電荷も入れる（CSV 用）。"""
    import pandas as pd

    c = result["condensed"]
    symbols = result["atoms"].get_chemical_symbols()
    cols = {"No.": range(1, len(symbols) + 1), "Atom": symbols,
            "Hirshfeld q": np.round(c["q"], 4), "CM5 q": np.round(c["cm5"], 4)}
    if ions:
        cols.update({"Hirshfeld q(N+1)": np.round(c["q+"], 4), "Hirshfeld q(N-1)": np.round(c["q-"], 4)})
    cols.update({"f+": np.round(c["f+"], 4), "f-": np.round(c["f-"], 4), "f0": np.round(c["f0"], 4),
                 "Δf": np.round(c["dual"], 4)})
    return pd.DataFrame(cols)


def _top(values, symbols, k=3):
    idx = np.argsort(values)[::-1][:k]
    return ", ".join(f"{symbols[i]}{i + 1} ({values[i]:.3f})" for i in idx)


def show(result, view):
    """選んだ関数の正と負の等値面を、原子の番号付きで 3D 表示する。"""
    import py3Dmol

    from .structure import xyz_block

    small, sgrid = downsample(result["fields"][view], result["grid"], DISPLAY_POINTS)
    small = np.where(np.abs(small) < DISPLAY_CUTOFF, 0.0, small)
    cube = cube_text(small, sgrid, result["numbers"], result["atom_coords"], view, " {:.3g}")
    atoms = result["atoms"]
    iso = result["isovalue"]
    v = py3Dmol.view(width=640, height=480)
    v.addModel(xyz_block(atoms.get_chemical_symbols(), atoms.positions, ""), "xyz")
    v.setStyle({"stick": {"radius": 0.12}, "sphere": {"scale": 0.2}})
    v.addVolumetricData(cube, "cube", {"isoval": iso, "color": POSITIVE_COLOR, "opacity": 0.8})
    v.addVolumetricData(cube, "cube", {"isoval": -iso, "color": NEGATIVE_COLOR, "opacity": 0.8})
    for i, (x, y, z) in enumerate(atoms.positions):
        v.addLabel(str(i + 1), {"position": {"x": float(x), "y": float(y), "z": float(z)}, "fontSize": 10,
                                "fontColor": "white", "backgroundOpacity": 0.6, "backgroundColor": "#555555"})
    v.setBackgroundColor("white")
    v.zoomTo()
    v.show()


def report(result, view):
    """表示して (files, log) を返す。"""
    from IPython.display import display

    res = result["res"]
    symbols = result["atoms"].get_chemical_symbols()
    c = result["condensed"]
    g = global_indices(res)

    lines = [f"States (same geometry): N = charge {res['N']['charge']:+d} / multiplicity {res['N']['multiplicity']}, "
             f"N+1 = {res['N+1']['charge']:+d} / {res['N+1']['multiplicity']}, "
             f"N−1 = {res['N-1']['charge']:+d} / {res['N-1']['multiplicity']}",
             f"Vertical ionization energy IP = E(N−1) − E(N): {g['IP']:.3f} eV",
             f"Vertical electron affinity EA = E(N) − E(N+1): {g['EA']:.3f} eV",
             f"Chemical potential μ = −(IP + EA)/2: {g['mu']:.3f} eV",
             f"Hardness η = IP − EA: {g['eta']:.3f} eV",
             f"Electrophilicity ω = μ²/2η: {g['omega']:.3f} eV"]
    if "HOMO" in g:
        lines.append(f"HOMO {g['HOMO']:.3f} eV, LUMO {g['LUMO']:.3f} eV (N electrons)")
    lines += [f"Largest f⁻ (sites attacked by electrophiles): {_top(c['f-'], symbols)}",
              f"Largest f⁺ (sites attacked by nucleophiles): {_top(c['f+'], symbols)}",
              f"Largest f⁰ (sites attacked by radicals): {_top(c['f0'], symbols)}"]
    print("\n".join(lines))
    if g["EA"] < 0:
        warn("The vertical electron affinity is negative: the extra electron of N+1 is not bound with this basis set, "
             "so f⁺ and the dual descriptor depend strongly on the basis set.",
             "Use def2-TZVPD (diffuse functions) for f⁺ and EA.")

    print(f"\nShown: {FUNCTIONS[view]}, isovalue ±{result['isovalue']} e/Bohr³ "
          "(green: positive, purple: negative). Atom numbers are the same as in the table.")
    show(result, view)

    df = table(result, ions=False)
    print("Atomic charges of the N-electron state (Hirshfeld and CM5) and condensed Fukui functions (Hirshfeld).")
    print("The CM5 correction depends only on the geometry, so CM5 gives the same Fukui values as Hirshfeld.")
    try:
        styled = df.style.hide(axis="index").background_gradient(subset=["f+", "f-", "f0"], cmap="Greens") \
            .background_gradient(subset=["Δf"], cmap="PRGn", vmin=-abs(df["Δf"]).max(), vmax=abs(df["Δf"]).max())
        display(styled)
    except ImportError:  # matplotlib がないとき
        display(df.style.hide(axis="index"))

    grid = result["grid"]
    log = [f"[Fukui functions] {res['functional']}/{res['basis']} ({res['backend']}), Hirshfeld (spherically averaged "
           f"free atoms, PySCF grid level {GRID_LEVEL}), cube grid {grid.shape[0]}×{grid.shape[1]}×{grid.shape[2]}, "
           f"spacing {grid.spacing:.4f} Bohr. CM5: Marenich et al., J. Chem. Theory Comput. 8, 527 (2012)"]
    log += [f"{k}: charge {res[k]['charge']:+d}, multiplicity {res[k]['multiplicity']}, E = {res[k]['energy']:.10f} Ha, "
            f"converged = {res[k]['converged']}, integrated electrons {t:.5f}"
            for k, t in zip(("N", "N+1", "N-1"), result["totals"])]
    log += lines + [""]
    numbers, coords = result["numbers"], result["atom_coords"]
    files = {"fukui.csv": table(result).to_csv(index=False)}
    names = {"f+": "fukui_plus", "f-": "fukui_minus", "f0": "fukui_zero", "dual": "dual_descriptor"}
    for key, fname in names.items():
        files[f"{fname}.cube"] = cube_text(result["fields"][key], grid, numbers, coords, f"{FUNCTIONS[key]} (e/Bohr^3)")
    files.update(gaussview_logs(result))
    return files, log


def gaussview_logs(result):
    """GaussView の電荷の色分けで見るための log。1つの量につき1つ（どれも Mulliken の欄に入れる）。"""
    from .gaussian import property_log

    res, c, atoms = result["res"], result["condensed"], result["atoms"]
    n = res["N"]
    method = f"{res['functional']}/{res['basis']} (gpu4pyscf)"
    quantities = {"gv_hirshfeld": ("Hirshfeld charges (N electrons)", c["q"]),
                  "gv_cm5": ("CM5 charges (N electrons)", c["cm5"]),
                  "gv_fukui_minus": ("condensed Fukui f- (Hirshfeld)", c["f-"]),
                  "gv_fukui_plus": ("condensed Fukui f+ (Hirshfeld)", c["f+"]),
                  "gv_fukui_zero": ("condensed Fukui f0 (Hirshfeld)", c["f0"]),
                  "gv_dual_descriptor": ("condensed dual descriptor f+ - f- (Hirshfeld)", c["dual"])}
    return {f"{name}.log": property_log(atoms, values, quantity, n["energy"], method, n["charge"], n["multiplicity"])
            for name, (quantity, values) in quantities.items()}
