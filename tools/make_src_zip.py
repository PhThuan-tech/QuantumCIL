"""Pack the source tree into tools/src_code.zip (input for the Kaggle notebook).

Includes the group-A tools (tools/*.py: eval_modes, qkd_modes, runlog, compare_two_runs...) and a COMMIT file
(git HEAD at packing time) so run_info.json records which commit produced the results. Excludes tools/outs,
tools/notebooks and the zip itself.
"""
import os
import subprocess
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {"__pycache__", "logs", "ckpt", ".git", ".idea", ".vscode"}
SKIP_REL = {os.path.join("tools", "outs"), os.path.join("tools", "notebooks")}
SKIP_EXT = (".pyc", ".zip", ".ipynb", ".pt", ".pth")
out = os.path.join(ROOT, "tools", "src_code.zip")

try:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                                text=True, cwd=ROOT).stdout.strip())
except Exception:
    commit, dirty = "", False

with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS and os.path.relpath(os.path.join(d, x), ROOT) not in SKIP_REL]
        for f in files:
            if f.endswith(SKIP_EXT) or f in (".DS_Store", "COMMIT"):
                continue
            p = os.path.join(d, f)
            z.write(p, os.path.relpath(p, ROOT))
    if commit:
        z.writestr("COMMIT", commit + "\n")
print("wrote", out, "| commit", commit or "(none)", "(DIRTY: có sửa chưa commit)" if dirty else "")
