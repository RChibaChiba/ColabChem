"""GPUとトークンの確認、ライブラリのインストール、Hugging Faceの認証、モデル読み込み。

モデルはこのモジュールの中に覚えておくので、同じセッションでノートのセルを何度実行しても
読み込みは1回で済む（ColabMLIP_Workflow で Opt → Scan → TS と続けるときも同じ）。
"""
import gc
import os
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version as _pkg_version

from .ui import ColabUMAError, ok, warn

FAIRCHEM_VERSION = "2.25.0"

# 追加の機能ごとに必要なもの。apt はシステムのライブラリ、pip は (配布名, 指定) の組
EXTRAS = {
    # fairchem が一緒に入れるもの。MLIP を使わない ColabDFT では別に入れる
    "structure": {"apt": [], "pip": [("ase", "ase"), ("py3Dmol", "py3Dmol")]},
    # 描いた構造（JSME）から 3D の座標を作る。「描く」を選んだときだけ入れる
    "draw": {"apt": [], "pip": [("rdkit", "rdkit")]},
    # DMF（pydmf）は IPOPT を使う。cyipopt は pip のバイナリがないので、apt の Ipopt からビルドする
    "ts": {
        "apt": ["coinor-libipopt-dev", "liblapack-dev", "libblas-dev", "pkg-config"],
        "pip": [("cyipopt", "cyipopt==1.7.0"), ("pydmf", "pydmf==1.2.2"), ("sella", "sella==2.6.0")],
    },
    "dft": {
        "apt": [],
        # gpu4pyscf は CUDA 12 版を使う。CUDA 13 版の 1.9.1 には sm_80 以降の GPU コードしかなく、T4（sm_75）で動かない。
        # CuPy は 14 系にする。14 系は cuda-pathfinder で、Colab に入っている CUDA 12 のライブラリ
        # （site-packages/nvidia/cuda_nvrtc/lib など）を見つける。13 系は見つけられず libnvrtc.so.12 のエラーになる。
        # 14 系は numpy<2.6 なので、Colab の numpy を変えず、再起動もいらない。
        # cuTENSOR がないと gpu4pyscf は cupy.einsum で計算する（pip の依存関係では入らない）。
        # 版はこの CuPy の wheel がビルドされた版（cupy/.data/_wheel.json）に合わせる
        "pip": [("cupy-cuda12x", "cupy-cuda12x==14.2.0"), ("cutensor-cu12", "cutensor-cu12==2.4.1"),
                ("gpu4pyscf-cuda12x", "gpu4pyscf-cuda12x==1.9.1"), ("pyscf-dispersion", "pyscf-dispersion")],
        # (残す配布, 同じ cupy/ に入る別の配布)。共有のファイルが壊れるので、両方消してから入れ直す
        "replace": ("cupy-cuda12x", ["cupy", "cupy-cuda11x", "cupy-cuda13x"]),
    },
}

# フォームで選べるモデル。UMA は facebook/UMA、OMol25 だけで学習した eSEN と AllScAIP は facebook/OMol25 から
# 重みを取る（Hugging Face でそれぞれ別にアクセス申請が要る）
UMA_MODELS = ("uma-s-1p1", "uma-s-1p2", "uma-s-1p2p1", "uma-m-1p1")
ESEN_MODELS = ("esen-sm-conserving-all-omol", "esen-sm-direct-all-omol", "esen-md-direct-all-omol")
ALLSCAIP_MODELS = ("allscaip-md-conserving-all-omol", "allscaip-md-direct-all-omol")
MODELS = UMA_MODELS + ESEN_MODELS + ALLSCAIP_MODELS
# direct のモデルを選んだときに勧める、同じ系統の conserving のモデル
_CONSERVING = {"esen": "esen-sm-conserving-all-omol", "allscaip": "allscaip-md-conserving-all-omol"}

DEVICE = None
_auth_ok = set()  # アクセスを確かめた Hugging Face のリポジトリ
_model = {"key": None, "predictor": None}


def model_repo(model_name):
    """モデルの重みがある Hugging Face のリポジトリ。"""
    return "facebook/UMA" if model_name.startswith("uma-") else "facebook/OMol25"


def model_family(model_name):
    """表示用のモデルの種類（UMA / eSEN / AllScAIP）。"""
    if model_name.startswith("esen-"):
        return "eSEN"
    if model_name.startswith("allscaip-"):
        return "AllScAIP"
    return "UMA"


def mlp_label():
    """読み込んだモデルの種類（UMA / eSEN / AllScAIP）。表やログの見出しに使う。まだ読み込んでいなければ MLIP。"""
    return model_family(_model["key"][0]) if _model["key"] else "MLIP"


def check_model(model_name):
    """フォームのモデル名を確かめる。"""
    if model_name not in MODELS:
        raise ColabUMAError(f"The model \"{model_name}\" is not supported.", f"Choose one of {', '.join(MODELS)}.",
                            ja=f"モデル「{model_name}」には対応していません。",
                            ja_hint=f"{', '.join(MODELS)} のどれかを選んでください。")
    if "-direct-" in model_name:
        safer = _CONSERVING[model_name.split("-")[0]]
        warn(f"{model_name} predicts forces directly, so they are not exact gradients of the energy.",
             f"Optimizations usually work, but for MD, frequencies and TS searches {safer} is safer.")


def _no_access_error(repo):
    url = f"https://huggingface.co/{repo}"
    return ColabUMAError(f"You do not have access to {repo} yet.",
                         f"Request access and accept the license at {url}, then run again once approved.",
                         ja=f"{repo} を使う権限がまだありません。",
                         ja_hint=f"{url} でアクセス申請してライセンスに同意し、承認されてからもう一度実行してください。")


def installed(pkg):
    try:
        return _pkg_version(pkg)
    except PackageNotFoundError:
        return None


def has_gpu():
    return shutil.which("nvidia-smi") is not None and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0


def check_gpu():
    # torch を読み込む前に nvidia-smi で調べる
    if not has_gpu():
        warn("No GPU was found, so the calculations run on the CPU. They will be much slower.",
             "Choose T4 GPU in Runtime → Change runtime type, then run all again.")


def ensure_token():
    # Hugging Faceのトークン（ノートに保存しない。検証はインストール後に行う）
    if os.environ.get("HF_TOKEN"):
        return
    try:
        from google.colab import userdata
        token = userdata.get("HF_TOKEN")
    except Exception:
        token = None
    if not token:
        warn("HF_TOKEN is not set in Colab's Secrets.",
             "Open the key icon (Secrets) in the left sidebar, add your token with the name HF_TOKEN, "
             "and turn on notebook access. For now you can also paste it in the box below.")
        from getpass import getpass
        token = getpass("Paste your Hugging Face access token and press Enter: ").strip()
    if not token:
        raise ColabUMAError("No Hugging Face access token was given.",
                            "Create a token with Read access at https://huggingface.co/settings/tokens and add it to Secrets as HF_TOKEN.",
                            ja="Hugging Faceのアクセストークンがありません。",
                            ja_hint="https://huggingface.co/settings/tokens でRead権限のトークンを作り、シークレットにHF_TOKENとして登録してください。")
    os.environ["HF_TOKEN"] = token


def _pip(args, what):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], capture_output=True, text=True)
    if r.returncode != 0:
        print("\n".join(r.stderr.strip().splitlines()[-15:]))
        raise ColabUMAError(f"Installing {what} failed (pip's messages are shown above).", "Use Runtime → Restart session, then run all again.",
                            ja=f"{what}のインストールに失敗しました（上にpipのメッセージを表示しています）。",
                            ja_hint="「ランタイム → セッションを再起動」してから、もう一度すべて実行してください。")


def _pip_uninstall(pkgs, what):
    r = subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", *pkgs], capture_output=True, text=True)
    if r.returncode != 0:
        print("\n".join(r.stderr.strip().splitlines()[-15:]))
        raise ColabUMAError(f"Preparing to install {what} failed (pip's messages are shown above).", "Use Runtime → Restart session, then run all again.",
                            ja=f"{what}のインストールの準備に失敗しました（上にpipのメッセージを表示しています）。",
                            ja_hint="「ランタイム → セッションを再起動」してから、もう一度すべて実行してください。")


def _install_extra(name):
    spec = EXTRAS[name]
    keep, others = spec.get("replace", (None, []))
    others = [pkg for pkg in others if installed(pkg)]
    missing = [pin for pkg, pin in spec["pip"]
               if (others and pkg == keep) or installed(pkg) is None or ("==" in pin and installed(pkg) != pin.split("==")[1])]
    if not missing:
        return False
    label = {"structure": "structure reading (ASE)", "draw": "3D from drawings (RDKit)", "ts": "TS search (DMF, Sella)",
             "dft": "DFT (gpu4pyscf)"}[name]
    print(f"Installing the libraries for {label}. This takes 1–2 minutes…")
    if spec["apt"]:
        if shutil.which("apt-get") is None:
            raise ColabUMAError(f"Could not install the system libraries needed for {label} (apt-get is missing).",
                                "Run the notebook on Google Colab.",
                                ja=f"{label} に必要なシステムのライブラリを入れられませんでした（apt-get がありません）。",
                                ja_hint="Google Colab で実行してください。")
        env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
        r = subprocess.run(["apt-get", "install", "-y", "-q", *spec["apt"]], capture_output=True, text=True, env=env)
        if r.returncode != 0:
            subprocess.run(["apt-get", "update", "-q"], capture_output=True, env=env)
            r = subprocess.run(["apt-get", "install", "-y", "-q", *spec["apt"]], capture_output=True, text=True, env=env)
        if r.returncode != 0:
            print("\n".join(r.stderr.strip().splitlines()[-15:]))
            raise ColabUMAError(f"Could not install the system libraries needed for {label} ({' '.join(spec['apt'])}).",
                                "Wait a while and run it again.",
                                ja=f"{label} に必要なシステムのライブラリ（{' '.join(spec['apt'])}）を入れられませんでした。",
                                ja_hint="しばらく待ってからもう一度実行してください。")
    numpy_before = installed("numpy")
    if others:
        _pip_uninstall(others + ([keep] if installed(keep) else []), label)
    _pip(missing, label)
    # ノートは先に numpy を読み込んでいる。CuPy の条件で numpy の版が変わることがある
    if "cupy" in sys.modules or ("numpy" in sys.modules and installed("numpy") != numpy_before):
        raise ColabUMAError("Installation finished, but the session must restart to replace libraries that are already loaded.",
                            "Use Runtime → Restart session, then run all again.",
                            ja="インストールは完了しましたが、読み込み済みのライブラリを入れ替えるためセッションの再起動が必要です。",
                            ja_hint="「ランタイム → セッションを再起動」してから、もう一度すべて実行してください。")
    return True


def setup(extras=(), model_name="uma-s-1p1"):
    """ライブラリのインストール（済みならスキップ）と Hugging Face の認証。DEVICE を返す。
    認証では model_name の重みがあるリポジトリ（facebook/UMA か facebook/OMol25）へのアクセスを確かめる。"""
    global DEVICE
    if installed("fairchem-core") != FAIRCHEM_VERSION or not installed("py3Dmol"):
        torch_loaded_before = "torch" in sys.modules
        print(f"Installing the libraries (fairchem-core {FAIRCHEM_VERSION}). This takes a few minutes…")
        _pip([f"fairchem-core=={FAIRCHEM_VERSION}", "py3Dmol"], "the libraries")
        if torch_loaded_before:
            raise ColabUMAError("Installation finished, but the session must restart to replace libraries that are already loaded.",
                                "Use Runtime → Restart session, then run all again.",
                                ja="インストールは完了しましたが、読み込み済みのライブラリを入れ替えるためセッションの再起動が必要です。",
                                ja_hint="「ランタイム → セッションを再起動」してから、もう一度すべて実行してください。")
        ok("Installation finished.")
    else:
        print(f"fairchem-core {FAIRCHEM_VERSION} is already installed. Skipping.")
    for name in extras:
        if _install_extra(name):
            ok("Additional libraries installed.")

    repo = model_repo(model_name)
    if repo not in _auth_ok:
        _check_hf_access(repo)
        _auth_ok.add(repo)
        ok(f"Hugging Face login and access to {repo} confirmed.")

    import torch

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device_name())
    return DEVICE


def setup_dft(drawing=False):
    """MLIP を使わない DFT だけのインストール。fairchem も Hugging Face の認証もいらない。DEVICE を返す。
    drawing なら、描いた構造を 3D にする RDKit も入れる。"""
    global DEVICE
    for name in ("structure", "dft") + (("draw",) if drawing else ()):
        if _install_extra(name):
            ok("Libraries installed.")
    DEVICE = "cuda" if has_gpu() else "cpu"
    print("Device:", device_name())
    return DEVICE


def device_name():
    if DEVICE != "cuda":
        return "CPU"
    r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else "GPU"


def _check_hf_access(repo="facebook/UMA"):
    from huggingface_hub import whoami
    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    try:
        whoami()
    except Exception as e:
        if getattr(getattr(e, "response", None), "status_code", None) == 401:
            raise ColabUMAError("The Hugging Face token is not valid.",
                                "Create a new token at https://huggingface.co/settings/tokens and update HF_TOKEN in Secrets.",
                                ja="Hugging Faceのトークンが無効です。",
                                ja_hint="https://huggingface.co/settings/tokens でトークンを作り直し、シークレットのHF_TOKENを更新してください。") from None
        raise ColabUMAError(f"Could not connect to Hugging Face ({e}).", "Wait a while and run it again.",
                            ja=f"Hugging Faceに接続できませんでした（{e}）。",
                            ja_hint="しばらく待ってからもう一度実行してください。") from None
    try:
        from huggingface_hub import auth_check
        auth_check(repo)
    except ImportError:
        pass  # 古いhuggingface_hubでは確認を省略し、モデル読み込み時に判定する
    except GatedRepoError:
        raise _no_access_error(repo) from None
    except RepositoryNotFoundError:
        raise ColabUMAError("The Hugging Face token is not valid.", "Create a new token and update HF_TOKEN in Secrets.",
                            ja="Hugging Faceのトークンが無効です。",
                            ja_hint="トークンを作り直し、シークレットのHF_TOKENを更新してください。") from None
    except HfHubHTTPError as e:
        raise ColabUMAError(f"Could not connect to Hugging Face ({e}).", "Wait a while and run it again.",
                            ja=f"Hugging Faceに接続できませんでした（{e}）。",
                            ja_hint="しばらく待ってからもう一度実行してください。") from None


def load_calculator(model_name, task_name):
    """UMA / eSEN / AllScAIP の ASE calculator を返す。同じモデルなら読み込みは1回だけ。"""
    import torch
    from fairchem.core import FAIRChemCalculator, pretrained_mlip
    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError

    key = (model_name, DEVICE)
    if _model["key"] != key:
        _model.update(key=None, predictor=None)
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        print(f"Loading {model_name} (the first download takes a few minutes)…")
        try:
            predictor = pretrained_mlip.get_predict_unit(model_name, device=DEVICE)
        except GatedRepoError:
            raise _no_access_error(model_repo(model_name)) from None
        except HfHubHTTPError as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status in (401, 403):
                url = f"https://huggingface.co/{model_repo(model_name)}"
                raise ColabUMAError("The model download was refused (no access).",
                                    f"Request access at {url} and check that the token is correct.",
                                    ja="モデルのダウンロードが拒否されました（アクセス権がありません）。",
                                    ja_hint=f"{url} でアクセス申請し、トークンが正しいか確認してください。") from None
            raise ColabUMAError(f"Could not download the model ({e}).", "Wait a while and run it again.",
                                ja=f"モデルをダウンロードできませんでした（{e}）。",
                                ja_hint="しばらく待ってからもう一度実行してください。") from None
        except KeyError:
            raise ColabUMAError(f"The model \"{model_name}\" is not in this version of fairchem.", "Choose another model in the form.",
                                ja=f"モデル名「{model_name}」はこのバージョンのfairchemにありません。",
                                ja_hint="フォームで別のモデルを選んでください。") from None
        _model.update(key=key, predictor=predictor)
        ok(f"{model_name} loaded.")
    else:
        print(f"{model_name} is already loaded. Skipping.")
    predictor = _model["predictor"]
    tasks = list(getattr(predictor, "dataset_to_tasks", {}) or {})
    if task_name not in tasks and len(tasks) == 1:
        task_name = tasks[0]  # 1つのデータセットだけで学習したモデル（eSEN など）はそのデータセットを使う
    return FAIRChemCalculator(predictor, task_name=task_name)


def _colabchem_commit():
    """共通コードを取ってきた git のコミット（短い形）。分からなければ空文字。"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        r = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def software_lines():
    import platform

    import ase
    import numpy as np

    from . import __version__

    commit = _colabchem_commit()
    lines = [f"ColabChem {__version__}" + (f" (commit {commit})" if commit else ""),
             f"Python {platform.python_version()}", f"ase {ase.__version__}"]
    for pkg in ("fairchem-core", "pydmf", "sella", "cyipopt", "gpu4pyscf-cuda12x", "cupy-cuda12x", "cutensor-cu12", "pyscf", "rdkit"):
        if installed(pkg):
            lines.append(f"{pkg} {installed(pkg)}")
    try:
        import torch
        lines.append(f"torch {torch.__version__}")
    except ImportError:
        pass
    lines += [f"numpy {np.__version__}", f"Device: {device_name() if DEVICE else '-'}"]
    return lines
