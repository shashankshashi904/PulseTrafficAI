Main and Phase 2 branchs - Contains both phase 1 and phase 2 implementation
Phase 1 brnach - Contains only phase 1 implementation for readme and requirement files check in main branch

Cloneing from git

git clone <YOUR_GITHUB_REPOSITORY_URL>
cd PulseTrafficAI

branch = main/phase1/phase2

git checkout <branch>
git pull origin <branch>

create .venv - virtual environment inside your PulseTrafficAI folder and install all requirement inside the virtual environment

python -m venv .venv

Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt

Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned ; (& "e:\Projects Architectures\PES\Sem4\PulseTrafficAI\.venv\Scripts\Activate.ps1")

starting backend

python -m uvicorn backend.app.main:app --reload

http://127.0.0.1:8000/docs

Staring frontend

python -m http.server 5500 --directory frontend

http://127.0.0.1:5500/