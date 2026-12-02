"""Pack the source tree into tools/src_code.zip (input for the Kaggle notebook)."""
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {"__pycache__", "logs", "ckpt", ".git", ".idea", ".vscode", "tools"}
SKIP_EXT = (".pyc", ".zip", ".ipynb", ".pt", ".pth")
out = os.path.join(ROOT, "tools", "src_code.zip")

with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        for f in files:
            if f.endswith(SKIP_EXT) or f == ".DS_Store":
                continue
            p = os.path.join(d, f)
            z.write(p, os.path.relpath(p, ROOT))
print("wrote", out)
