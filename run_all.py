"""Run the full pipeline: python run_all.py"""
import subprocess, sys
from pathlib import Path

SRC = Path(__file__).parent / "src"
for step in ["01_prepare.py", "02_pd_model.py", "03_lgd_ead.py",
             "04_lifetime_pd.py", "05_ecl.py"]:
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, step], cwd=SRC, check=True)
