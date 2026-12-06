# 개발 환경 준비 (Windows PowerShell)
git config core.hooksPath .githooks
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
