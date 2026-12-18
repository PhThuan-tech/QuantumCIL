"""Pack the source tree into tools/qkd_src_<commit>.zip (input for the Kaggle notebook).

The name carries the short git commit, so an older zip is never overwritten (an existing file of the same name is
left alone unless --force). Includes tools/**/*.py and a COMMIT file (git HEAD) so run_info.json records the commit.
Excludes tools/outs, tools/notebooks and *.zip. Name gets a _dirty suffix if tracked files have uncommitted edits.
"""
import os
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {"__pycache__", "logs", "ckpt", ".git", ".idea", ".vscode"}
SKIP_REL = {os.path.join("tools", "outs"), os.path.join("tools", "notebooks"), "notes", "results"}
SKIP_EXT = (".pyc", ".zip", ".ipynb", ".pt", ".pth")


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT).stdout.strip()


commit = git("rev-parse", "HEAD")
dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
tag = (commit[:7] if commit else "nogit") + ("_dirty" if dirty else "")
out = os.path.join(ROOT, "tools", f"qkd_src_{tag}.zip")
if os.path.exists(out) and "--force" not in sys.argv:
    sys.exit(f"{out} đã tồn tại (không ghi đè). Commit thay đổi để có tên mới, hoặc dùng --force.")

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
