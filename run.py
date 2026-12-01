"""Single entry point for the modelling phase — run everything from the VS Code terminal.

    python run.py check                      # check that the data can be read (manifest + images)
    python run.py test                       # automated tests on synthetic data
    python run.py pilot [--smoke]            # task-selection pilot (H1/H2/H3); --smoke = 2 epochs, 3 folds
    python run.py figure                     # preprocessing verification figure + retina-crop check
    python run.py ablation [--report-only]   # preprocessing ablation (resumes where it stopped)
    python run.py baselines [--report-only]  # H3 baselines with the final preprocessing (3 seeds) + statistical comparison
    python run.py attention [--report-only]  # proposed attention model (ablation of B, C, A) vs. baselines
    python run.py tune [--final-only | --report-only]   # Optuna tuning (resumable) + final evaluation
    python run.py h4                         # tasks H4a/H4b + rare-class analysis (resumable)
    python run.py experiment --config configs/experiments/<x>.yaml [--report-only]
    python run.py train --task h3_multiclass --model late_fusion [-o train.epochs=5 ...]
    python run.py app --checkpoint results/experiments/h3_multiclass/late_fusion/fold_0/best.pt
    python run.py gpu                        # is the GPU visible to PyTorch?

Any extra arguments are passed on to the underlying script. The output is shown in the terminal and also
saved to logs/<command>_<date-time>.log. Closing VS Code (or the terminal) stops the run.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def project_python() -> str:
    """Always run the steps with the project's virtual environment (.venv), even if run.py was started with
    another Python (e.g. a terminal where the environment is not activated)."""
    for cand in (ROOT / ".venv" / "Scripts" / "python.exe", ROOT / ".venv" / "bin" / "python"):
        if cand.exists():
            return str(cand)
    return sys.executable

COMMANDS = {
    "check": (["scripts/check_data_modelacao.py"], "check that the data can be read"),
    "test": (["-m", "pytest", "-q", "-p", "no:cacheprovider"], "automated tests (synthetic data)"),
    "pilot": (["-m", "octa500.modelacao.pilot"], "task-selection pilot"),
    "figure": (["scripts/figura_preprocessamento.py"], "preprocessing verification figure"),
    "ablation": (["-m", "octa500.modelacao.preproc_ablation"], "preprocessing ablation"),
    "train": (["-m", "octa500.modelacao.train"], "train one (task, model) with cross-validation"),
    "baselines": (["-m", "octa500.modelacao.experiments"], "H3 baselines (final preprocessing, 3 seeds) + comparison"),
    "attention": (["-m", "octa500.modelacao.experiments", "--config", "configs/experiments/h3_attention.yaml"],
                  "proposed attention model: cumulative ablation (B, C, A) + comparison with the baselines"),
    "tune": (["-m", "octa500.modelacao.tuning"],
             "Optuna tuning (inner validation) of hier_BCA and hier_none + final test evaluation + comparison"),
    "experiment": (["-m", "octa500.modelacao.experiments"], "any experiment: python run.py experiment --config <yaml>"),
    "h4": ([["-m", "octa500.modelacao.experiments", "--config", "configs/experiments/h4a_common.yaml"],
            ["-m", "octa500.modelacao.experiments", "--config", "configs/experiments/h4b_amd_cnv.yaml"],
            ["scripts/analise_classes_raras.py"]],
           "tasks H4a + H4b (5 models x 5 seeds, ensembles) + effect of the rare classes"),
    "app": (["app/app.py"], "prototype (opens in the browser)"),
    "gpu": (["-c", "import torch; ok = torch.cuda.is_available(); "
                   "print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if ok else 'not available')"],
            "check the GPU"),
}

SMOKE = {"pilot": ["-o", "train.epochs=2", "cv.n_folds=3",
                   "output.results_dir=_arquivo/teste_rapido_piloto/experiments_smoke",
                   "output.splits_dir=_arquivo/teste_rapido_piloto/splits_smoke"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=COMMANDS, help=" | ".join(f"{k}: {v[1]}" for k, v in COMMANDS.items()))
    ap.add_argument("--smoke", action="store_true", help="quick version (pilot only)")
    ap.add_argument("--no-log", action="store_true", help="do not write a log file")
    args, extra = ap.parse_known_args()

    spec = COMMANDS[args.command][0]
    steps = spec if spec and isinstance(spec[0], list) else [spec]
    code = 0
    for i, step in enumerate(steps):
        cmd = [project_python(), *step]
        if args.smoke:
            cmd += SMOKE.get(args.command, [])
        cmd += extra if (len(steps) == 1 or step[0] == "-m") else []  # multi-step: extra args go to the experiment steps
        if len(steps) > 1:
            print(f"\n[run.py] step {i + 1}/{len(steps)}", flush=True)
        code = run_step(cmd, args)
        if code != 0:
            break
    return code


def run_step(cmd: list[str], args) -> int:

    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    log = None
    if not args.no_log and args.command not in ("gpu",):
        (ROOT / "logs").mkdir(exist_ok=True)
        log_path = ROOT / "logs" / f"{args.command}_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
        log = open(log_path, "w", encoding="utf-8")
        print(f"[run.py] {' '.join(cmd[1:])}\n[run.py] log: {log_path.relative_to(ROOT)}\n", flush=True)

    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if log:
                log.write(line)
                log.flush()
        code = proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        code = proc.wait()
        print("\n[run.py] interrupted")
    finally:
        if log:
            log.write(f"\n[run.py] exit code {proc.returncode}\n")
            log.close()
    print(f"\n[run.py] {'done' if code == 0 else f'finished with exit code {code}'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
