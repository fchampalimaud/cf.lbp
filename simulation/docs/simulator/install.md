# Installing the Simulator

## Download and run

No git, no terminal commands to remember — just one file.

=== "Windows"

    [Download lbp_install_v0.25.3.bat](../assets/downloads/lbp_install_v0.25.3.bat){ .md-button download="lbp_install_v0.25.3.bat" }

    Save it anywhere and double-click it.

=== "macOS / Linux"

    [Download lbp_install_v0.25.3.sh](../assets/downloads/lbp_install_v0.25.3.sh){ .md-button download="lbp_install_v0.25.3.sh" }

    Downloaded files aren't executable by default, so open a terminal where you saved it and run:

    ```bash
    bash lbp_install_v0.25.3.sh
    ```

First run downloads the simulator (no git required), installs [uv](https://docs.astral.sh/uv/) if
needed, then uses it to install the right Python version and all dependencies into an isolated
environment, and launches the app.

## Running it again

The easiest way: the first run adds an **LBP Simulator** shortcut (with the app's icon) to your
Desktop, and an **LBPSimulator** launcher with the same icon right inside the `app` folder —
double-click either one from now on.

If you'd rather not rely on the shortcut, the installer asked you to pick a folder (default
`LBPSimulator` in your home folder) with two subfolders inside it:

- `app/` — the program itself; replaced whenever you update
- `lbp_files/` — everything you make (sessions, networks, brains, logs); copy or back up this one
  folder and nothing else

=== "Windows"

    Open the `app` folder and double-click `LBPSimulator` (or `start.bat`, which it just launches).

=== "macOS / Linux"

    Open a terminal in the `app` folder and run `./start.sh`.

No need to download or run the installer again — either of those is all you need from now on. After
that, updates go through the **↻** button in the app itself. Running a newer installer over an
existing install also works: it offers to update `app/` first, and never touches `lbp_files/`.

---

## Alternative: clone with git

Already comfortable with git? Clone the repository directly instead of downloading the installer:

```bash
git clone https://github.com/fchampalimaud/cf.lbp.git
cd cf.lbp/simulation
```

=== "Windows"

    ```
    start.bat
    ```

=== "macOS / Linux"

    ```bash
    ./start.sh
    ```

Same effect as the installer above — `start.bat`/`start.sh` bootstrap Python via `uv` and launch
the app — it just assumes you already have the code on disk.

---

## Manual install

Prefer to manage Python yourself instead of using `start.bat`/`start.sh`? You'll need **Python
3.10+** and **pip**.

=== "Windows"

    Download the installer from [python.org/downloads](https://www.python.org/downloads/).
    During setup, tick **"Add Python to PATH"** before clicking Install.

=== "macOS"

    ```bash
    brew install python
    ```

    Use `python3` and `pip3` in place of `python` and `pip` below.

=== "Linux"

    ```bash
    sudo apt install python3-pip   # Debian / Ubuntu — use dnf/pacman/etc. on other distros
    ```

    Use `python3` and `pip3` in place of `python` and `pip` below.

Then install dependencies and run:

```bash
pip install -r requirements.txt
python LBPSimulator.py
```

---

## Optional extras

### In-app documentation viewer

The **?** help button in layer and weight dialogs opens documentation in a browser by default. To render it inline instead, install the WebEngine:

```bash
pip install PySide6-WebEngine
```

### Session video recording

The Session tab's video capture needs `imageio`:

```bash
pip install imageio imageio-ffmpeg
```

---

## Updating

**From the app** — click the **↻** next to the *Simulation* title (the simulator also checks quietly at start-up; the icon turns green with the new version in its tooltip when one is available). It downloads the latest version from the public repository, replaces the app's own files and restarts. Your files are not touched.

**With git** — if you cloned the repository:

```bash
git pull
```

Either way, re-run `start.bat`/`start.sh` (or `pip install -r requirements.txt` for a manual install) to pick up any new dependencies. No database migrations or build steps needed — the simulator is pure Python.

## Your files

Everything you create — sessions, networks, worlds, motifs, brains, logs, videos — is saved in
**`lbp_files/`**, the sibling folder next to `app/` that the installer set up (an older install
without that split keeps using **`~/LBPSimulator`** directly) — never inside the app's own folder,
so updates can't touch it. Session tab → **My files** shows the folder, opens it, or moves it
somewhere else. The sessions and networks that ship with the simulator (Tutorials, Demos, Default)
are marked 🔒 and are read-only; saving one writes your own copy. If you used the simulator before
this folder existed, your files are moved there automatically the first time a new version starts.

---

## Troubleshooting

### macOS — Apple Silicon (M-chip) with conda

If you installed the simulator into a conda environment and see this error at launch:

```
ImportError: You are running an x86_64 build of Python on an Apple Silicon machine.
This is not supported by MuJoCo.
```

your conda environment was created for Intel/x86_64 and is running under Rosetta. MuJoCo requires a **native arm64 Python**. Fix:

**1. Confirm the hardware and the problem**

```bash
sysctl -n hw.optional.arm64             # prints 1 → Apple Silicon hardware
python -c "import platform; print(platform.machine())"  # x86_64 → wrong env
```

**2. Rebuild the env as native arm64**

```bash
conda deactivate
conda env remove -n LittleBrain -y
CONDA_SUBDIR=osx-arm64 conda create -n LittleBrain python=3.11 -y
conda activate LittleBrain
conda config --env --set subdir osx-arm64
python -c "import platform; print(platform.machine())"  # must now print: arm64
```

Do not continue until that prints `arm64`.

**3. Install runtime dependencies**

```bash
pip install --only-binary=:all: "PySide6>=6.5" "pyqtgraph>=0.13" "numpy>=1.24" "torch>=2.0" "mujoco>=3.0,<4"
```

The `--only-binary=:all:` flag prevents pip from trying to compile anything from source (the
most common cause of install failures on Apple Silicon). `libcst` and `pytest` from the
repository's full `requirements.txt` are developer-only tools — skip them when just running the
simulator.

**4. Verify and launch**

```bash
python -c "import platform, mujoco, torch; print(platform.machine(), mujoco.__version__, torch.__version__)"
# arm64 3.x 2.x

python LBPSimulator.py
```

**If the env still prints x86_64 after step 2**, your base Anaconda cannot build arm64 envs.
Install [Miniforge (arm64)](https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-arm64.sh) once, open a new terminal, then redo steps 2–4 with the Miniforge `conda`.

### Collision sensors fire with nothing touching

Turn on collision logging and launch from a terminal. The terminal then prints, for each
sector, what the sensor touches, where, and how deep:

```bat
:: Windows (cmd), in the app folder
set LBP_DEBUG_COLLISION=1
start.bat
```

```bash
# macOS / Linux, in the app folder
LBP_DEBUG_COLLISION=1 ./start.sh
```

Reproduce the problem, then copy the `[collision-debug]` lines from the terminal into your bug
report.
