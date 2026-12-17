"""Set up a Colab server for a lesson's exercise notebook.

The kernel of the notebook runs on the server and sees the server's disk, not the
student's laptop. `install` puts there what the notebook needs: the course code, its
packages beside Colab's own torch, the student's uploaded `exercises` folder, and an
Optuna store on Google Drive that outlives the server.

A notebook fetches this file from GitHub and calls `install` in its first code cell.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

SOURCE = "https://github.com/raoulg/MADS-MachineLearning-course.git"
CONTENT = Path("/content")
REPO = CONTENT / "MADS-MachineLearning-course"
# where "Upload to Colab" of VS Code puts the exercises folder of the laptop
UPLOADED = CONTENT / "exercises"
DRIVE = CONTENT / "drive"
STORE = DRIVE / "MyDrive" / "MADS-ML" / "optuna"


def fetch_course(lesson_folder: str) -> None:
    """Clone the parts of the course a lesson's notebook uses: the `hpo` package, the
    run protocol it reads from `scripts/`, and the folder of the lesson."""
    if REPO.exists():
        return
    subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", "master",
         "--filter=blob:none", "--sparse", SOURCE, str(REPO)],
        check=True,
    )  # fmt: skip
    subprocess.run(
        ["git", "-C", str(REPO), "sparse-checkout", "set",
         "src", "scripts", f"notebooks/{lesson_folder}"],
        check=True,
    )  # fmt: skip


def place_uploaded_exercises(lesson_folder: str) -> bool:
    """Put the uploaded `exercises` folder in place of the fetched one. True when there
    was an upload."""
    if not UPLOADED.exists():
        return False
    shutil.copytree(
        UPLOADED,
        REPO / "notebooks" / lesson_folder / "exercises",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    return True


def install_packages() -> None:
    """Install the course with pip, around the torch and torchvision Colab came with:
    those are the builds that run on Colab's GPU."""
    keep_torch = CONTENT / "keep-torch.txt"
    keep_torch.write_text(
        "".join(
            f"{name}=={metadata.version(name)}\n" for name in ("torch", "torchvision")
        ),
        encoding="utf-8",
    )
    before = {d.name.lower(): d.version for d in metadata.distributions()}
    pip_install = [sys.executable, "-m", "pip", "install", "-q", "-c", str(keep_torch)]
    for _ in range(10):
        result = subprocess.run(
            [*pip_install, "-e", str(REPO), "notebooktester"],
            capture_output=True,
            check=False,
            text=True,
            encoding="utf-8",
        )
        # a package the server's system (apt) installed has no file list, so pip cannot
        # replace it: install the newer one over it, then try again
        blocked = re.search(r"Cannot uninstall (\S+)", result.stderr)
        if result.returncode == 0 or blocked is None:
            break
        subprocess.run(
            [*pip_install, "--ignore-installed", "--no-deps", blocked.group(1)],
            capture_output=True,
            check=False,
        )
    if result.returncode != 0:
        # a notebook does not show what a subprocess prints: pip's own message, here
        raise RuntimeError(
            "pip could not install the course:\n" + result.stderr[-4000:]
        )
    after = {d.name.lower(): d.version for d in metadata.distributions()}
    changed = {
        name.replace("-", "_")
        for name, version in after.items()
        if before.get(name) != version
    }
    loaded = {module.split(".")[0].lower() for module in sys.modules}
    if changed & loaded:
        raise RuntimeError(
            "pip changed a package this kernel had already loaded: restart the kernel "
            "(Restart in the toolbar of the notebook) and run this cell again"
        )


def store_on_drive(github_login: str) -> None:
    """Mount Google Drive and point the Optuna store at it. With a login, keep it there
    as the author of the student's studies: the server has no `gh` to ask."""
    from google.colab import drive  # ty: ignore[import-not-found]

    drive.mount(str(DRIVE))
    STORE.mkdir(parents=True, exist_ok=True)
    os.environ["MADS_OPTUNA_ROOT"] = str(STORE)
    if github_login.strip():
        (STORE / "login").write_text(
            github_login.strip().lower() + "\n", encoding="utf-8"
        )


def require_gpu() -> None:
    """Stop when the server has no NVIDIA GPU: a CPU server, or one with a TPU, on which
    torch trains on cpu. `nvidia-smi` answers without loading torch into the kernel."""
    try:
        found = subprocess.run(["nvidia-smi"], capture_output=True, check=False)
    except FileNotFoundError:
        found = None
    if found is None or found.returncode != 0:
        raise RuntimeError(
            "this Colab server has no GPU, so the runs would train on cpu, as on your "
            "laptop. Remove the server and pick one with a GPU: Select Kernel > Colab > "
            "New Colab Server > GPU > T4. A TPU is no GPU: torch does not train on it."
        )


def install(lesson_folder: str, github_login: str = "") -> None:
    """Make the kernel ready for the notebook of `lesson_folder` (as
    "5_unsupervised"): after this call it imports `hpo` and `exercises`, works from the
    lesson folder and writes its runs to Drive. A server without a GPU is refused."""
    require_gpu()
    store_on_drive(github_login)
    fetch_course(lesson_folder)
    uploaded = place_uploaded_exercises(lesson_folder)
    install_packages()
    # the editable install is read when Python starts; this kernel finds hpo here
    sys.path.insert(0, str(REPO / "src"))
    os.chdir(REPO / "notebooks" / lesson_folder)
    code = "your uploaded exercises" if uploaded else "the course as handed out"
    print(f"on Colab: the code is {code}; the runs go to {STORE}")
