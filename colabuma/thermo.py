"""振動数から熱化学の補正（ZPE・内部エネルギー・エンタルピー・エントロピー・ギブズエネルギー）を求める。

理想気体・剛体回転子・調和振動子（RRHO）で計算する（Gaussian の freq と同じ考え方）。あわせて、低い振動数の
エントロピーを自由回転子に近づける Grimme の quasi-RRHO（ν0 = 100 cm⁻¹）のギブズエネルギーも出す。
低い振動数が多い分子（触媒と基質の会合体など）では、quasi-RRHO のほうが ΔG の信頼性が高い。

エネルギーの補正は Hartree で返す。電子エネルギー（MLIP や DFT の E）に足すと H や G になる。
"""
import math

import numpy as np

# 物理定数（SI、CODATA 2018）
KB = 1.380649e-23  # J/K
H_PLANCK = 6.62607015e-34  # J s
C_CM = 2.99792458e10  # cm/s
NA = 6.02214076e23  # 1/mol
R = KB * NA  # J/(mol K)
AMU = 1.66053906660e-27  # kg
ATM = 101325.0  # Pa
J_PER_HARTREE = 4.3597447222071e-18 * NA  # J/mol
KCAL = 4184.0  # J
KCALMOL_PER_HARTREE = J_PER_HARTREE / KCAL

QRRHO_NU0 = 100.0  # cm^-1。Grimme の quasi-RRHO で、これより低い振動を自由回転子に近づける
QRRHO_ALPHA = 4
B_AV = 1e-44  # kg m^2。自由回転子の慣性モーメントの上限（Grimme 2012）
NOISE_IMAG = 20.0  # cm^-1。これより小さい虚振動は数値誤差とみなし、実数の振動として扱う

def check_form(temperature, standard_state):
    """フォームの温度と標準状態を確かめる。"""
    from .ui import ColabUMAError

    if not temperature > 0:
        raise ColabUMAError("The temperature must be positive (K).", "Room temperature is 298.15 K.",
                            ja="温度は正の値（K）にしてください。", ja_hint="室温は 298.15 K です。")
    if standard_state_key(standard_state) != standard_state.strip() and standard_state.strip() not in ("1 M",):
        raise ColabUMAError(f"The standard state \"{standard_state}\" is not supported.", "Choose 1 atm or 1 mol/L.",
                            ja=f"標準状態「{standard_state}」には対応していません。", ja_hint="1 atm か 1 mol/L を選んでください。")


def standard_state_key(text):
    """フォームの標準状態を "1 atm" か "1 mol/L" にする。"""
    t = (text or "").strip().lower().replace(" ", "")
    if t.startswith(("1m", "1mol")):
        return "1 mol/L"
    return "1 atm"


def _vib_terms(nu_cm, T):
    """調和振動子の ZPE・熱エネルギー（ZPE 込み）・エントロピー（J/mol, J/(mol K)）。nu_cm は正の振動数。"""
    theta = H_PLANCK * C_CM * nu_cm / KB  # K
    x = theta / T
    zpe = R * theta / 2
    e = R * theta * (0.5 + 1.0 / np.expm1(x))
    s = R * (x / np.expm1(x) - np.log1p(-np.exp(-x)))
    return zpe, e, s


def _free_rotor_entropy(nu_cm, T):
    """Grimme の quasi-RRHO で使う、振動数 ν の振動に対応する自由回転子のエントロピー（J/(mol K)）。"""
    nu_hz = C_CM * nu_cm
    mu = H_PLANCK / (8 * math.pi ** 2 * nu_hz)  # kg m^2
    mu_eff = mu * B_AV / (mu + B_AV)
    return R * (0.5 + np.log(np.sqrt(8 * math.pi ** 3 * mu_eff * KB * T / H_PLANCK ** 2)))


def compute(atoms, freqs, multiplicity, temperature=298.15, standard_state="1 atm", symmetry_number=1):
    """atoms（ASE）と振動数（cm^-1、虚振動は負）から熱化学の補正を求めて dict で返す。

    虚振動のうち |ν| が NOISE_IMAG 以上のもの（TS の反応座標など）は除く。それより小さいものは数値誤差とみなし、
    |ν| の実数の振動として扱う。
    """
    T = float(temperature)
    state = standard_state_key(standard_state)
    freqs = np.asarray(freqs, dtype=float)
    used = np.abs(freqs[freqs > -NOISE_IMAG])
    used = used[used > 1e-3]  # 0 の振動は寄与しない（対数が発散する）
    n_excluded = int((freqs <= -NOISE_IMAG).sum())
    n_small_imag = int(((freqs < 0) & (freqs > -NOISE_IMAG)).sum())

    # 並進（Sackur-Tetrode）。標準状態の体積は 1 atm なら kT/P、1 mol/L なら 1 L / N_A
    m = float(atoms.get_masses().sum()) * AMU
    volume = KB * T / ATM if state == "1 atm" else 1e-3 / NA
    q_t = (2 * math.pi * m * KB * T / H_PLANCK ** 2) ** 1.5 * volume
    s_trans = R * (math.log(q_t) + 2.5)
    e_trans = 1.5 * R * T

    # 回転（剛体回転子）
    moments = np.sort(np.asarray(atoms.get_moments_of_inertia())) * AMU * 1e-20  # amu Å^2 → kg m^2
    if len(atoms) == 1:
        s_rot, e_rot, shape = 0.0, 0.0, "atom"
    elif moments[0] < 1e-3 * moments[2]:
        q_r = 8 * math.pi ** 2 * moments[2] * KB * T / (symmetry_number * H_PLANCK ** 2)
        s_rot, e_rot, shape = R * (math.log(q_r) + 1.0), R * T, "linear"
    else:
        q_r = (math.sqrt(math.pi) / symmetry_number
               * (8 * math.pi ** 2 * KB * T / H_PLANCK ** 2) ** 1.5 * math.sqrt(float(np.prod(moments))))
        s_rot, e_rot, shape = R * (math.log(q_r) + 1.5), 1.5 * R * T, "nonlinear"

    # 電子（スピンの縮退だけ）
    s_elec = R * math.log(int(multiplicity))

    # 振動
    if len(used):
        zpe_i, e_vib_i, s_vib_i = _vib_terms(used, T)
        w = 1.0 / (1.0 + (QRRHO_NU0 / used) ** QRRHO_ALPHA)
        s_vib_q = float((w * s_vib_i + (1 - w) * _free_rotor_entropy(used, T)).sum())
        zpe, e_vib, s_vib = float(zpe_i.sum()), float(e_vib_i.sum()), float(s_vib_i.sum())
    else:
        zpe = e_vib = s_vib = s_vib_q = 0.0

    u_corr = e_trans + e_rot + e_vib
    h_corr = u_corr + R * T
    s_tot = s_trans + s_rot + s_elec + s_vib
    s_tot_q = s_trans + s_rot + s_elec + s_vib_q
    to_ha = 1.0 / J_PER_HARTREE
    return {
        "temperature": T, "standard_state": state, "symmetry_number": symmetry_number, "shape": shape,
        "zpe": zpe * to_ha, "u_corr": u_corr * to_ha, "h_corr": h_corr * to_ha,
        "g_corr": (h_corr - T * s_tot) * to_ha, "g_corr_qrrho": (h_corr - T * s_tot_q) * to_ha,
        "s_total": s_tot, "s_total_qrrho": s_tot_q,  # J/(mol K)
        "s_parts": {"translation": s_trans, "rotation": s_rot, "electronic": s_elec, "vibration": s_vib,
                    "vibration (quasi-RRHO)": s_vib_q},
        "n_modes": int(len(used)), "n_excluded_imag": n_excluded, "n_small_imag": n_small_imag,
        "n_low": int((used < QRRHO_NU0).sum()),
    }


def pressure_atm(th):
    """標準状態に対応する圧力（atm）。Gaussian の出力の Pressure 欄に書く値。"""
    if th["standard_state"] == "1 atm":
        return 1.0
    return 1000.0 * R * th["temperature"] / ATM  # 1 mol/L の理想気体の圧力（298.15 K で 24.47 atm）


def table_rows(th, e_elec_ha):
    """表示用の (項目, 値) のリスト。e_elec_ha は電子エネルギー（Hartree）。"""
    cal = 1.0 / 4.184  # J → cal
    return [
        ("Temperature", f"{th['temperature']:.2f} K"),
        ("Standard state", th["standard_state"]),
        ("Zero-point energy", f"{th['zpe']:.6f} Ha ({th['zpe'] * KCALMOL_PER_HARTREE:.2f} kcal/mol)"),
        ("Thermal correction to H", f"{th['h_corr']:.6f} Ha ({th['h_corr'] * KCALMOL_PER_HARTREE:.2f} kcal/mol)"),
        ("Entropy S (RRHO)", f"{th['s_total'] * cal:.3f} cal/(mol K)"),
        ("Entropy S (quasi-RRHO)", f"{th['s_total_qrrho'] * cal:.3f} cal/(mol K)"),
        ("Thermal correction to G (RRHO)", f"{th['g_corr']:.6f} Ha ({th['g_corr'] * KCALMOL_PER_HARTREE:.2f} kcal/mol)"),
        ("Thermal correction to G (quasi-RRHO)",
         f"{th['g_corr_qrrho']:.6f} Ha ({th['g_corr_qrrho'] * KCALMOL_PER_HARTREE:.2f} kcal/mol)"),
        ("E + ZPE", f"{e_elec_ha + th['zpe']:.8f} Ha"),
        ("H = E + H corr.", f"{e_elec_ha + th['h_corr']:.8f} Ha"),
        ("G = E + G corr. (RRHO)", f"{e_elec_ha + th['g_corr']:.8f} Ha"),
        ("G = E + G corr. (quasi-RRHO)", f"{e_elec_ha + th['g_corr_qrrho']:.8f} Ha"),
    ]


def notes(th):
    """表の下に出す注意の文（英語）のリスト。"""
    out = []
    if th["n_excluded_imag"]:
        out.append(f"{th['n_excluded_imag']} imaginary frequency(ies) (|ν| ≥ {NOISE_IMAG:.0f} cm⁻¹) are left out "
                   "(for a TS, the reaction coordinate).")
    if th["n_small_imag"]:
        out.append(f"{th['n_small_imag']} small imaginary frequency(ies) (|ν| < {NOISE_IMAG:.0f} cm⁻¹) are treated as "
                   "numerical noise and counted as real frequencies of the same size.")
    if th["n_low"]:
        out.append(f"{th['n_low']} mode(s) are below {QRRHO_NU0:.0f} cm⁻¹. Their entropy is uncertain in RRHO; "
                   "the quasi-RRHO value is more reliable.")
    out.append(f"Symmetry number σ = {th['symmetry_number']} (not detected). For a symmetric molecule, "
               "subtract RT ln σ from G yourself.")
    return out


def log_lines(th, e_elec_ha, title):
    """log.txt に書く行。"""
    lines = [f"[{title}]"] + [f"{k}: {v}" for k, v in table_rows(th, e_elec_ha)]
    lines += [f"Entropy parts (J/(mol K)): " + ", ".join(f"{k} {v:.3f}" for k, v in th["s_parts"].items())]
    lines += [f"Modes used: {th['n_modes']} ({th['shape']})"] + notes(th) + [""]
    return lines


def show(th, e_elec_ha, label=""):
    """熱化学の表を表示する。"""
    import pandas as pd
    from IPython.display import display

    rows = table_rows(th, e_elec_ha)
    print(f"Thermochemistry{' of ' + label if label else ''} (ideal gas, rigid rotor, harmonic oscillator; "
          f"quasi-RRHO after Grimme, ν0 = {QRRHO_NU0:.0f} cm⁻¹):")
    display(pd.DataFrame({"Value": [v for _, v in rows]}, index=[k for k, _ in rows]))
    for n in notes(th):
        print("  " + n)
