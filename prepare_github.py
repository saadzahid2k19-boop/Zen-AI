"""Gets Zen AI ready for GitHub: makes ../Zen-AI-github, a clean copy of the project to upload.

What goes in:   the code, tests, Dockerfile, GitHub Actions, screenshots, the test results, the trained models,
                the app data (every bank's scores since 2018, 21 MB) and the document passages + their search
                index, so anyone can run the app (or the Docker image) straight after cloning
What stays out: config.json (your keys), .venv, logs, the 700 MB FDIC download and the original PDFs (the scripts
                download them again: Download data.bat, Prepare documents.bat)

Run:  python prepare_github.py     (or double-click "Prepare for GitHub.bat")
"""
import re
import shutil

from zen.config import DATA, ROOT

CLEAN = ROOT.parent / "Zen-AI-github"
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "desktop.ini", "Thumbs.db", "*.part")
FILES = [".gitignore", ".dockerignore", "Dockerfile", "start.sh", "LICENSE", "README.md", "pytest.ini",
         "requirements.txt", "requirements-test.txt",
         "check_data.py", "download_data.py", "train_model.py", "bank_run_check.py", "prepare_documents.py",
         "run_rag_evals.py", "ask.py", "build_app_data.py", "ask_assistant.py", "run_assistant_evals.py",
         "api.py", "app.py", "ui.py", ".streamlit/config.toml", "ci.yml", "prepare_github.py"]
FOLDERS = ["zen", "tests", "evals", "models", "screenshots"]
RESULTS = ["data_check.json", "download_summary.json", "model_results.json", "bank_run_results.json",
           "documents_summary.json", "rag_eval.json", "assistant_eval.json"]
DATA_FILES = ["app/bank_scores.pkl.gz", "app/failed_banks.pkl.gz", "app/info.json", "docs/chunks.jsonl",
              "docs/embeddings.npy", "docs/embeddings.json", "fdic/failures.csv"]


def main():
    missing = [f for f in DATA_FILES if not (DATA / f).exists()]
    if missing:
        raise SystemExit(f"Missing {missing}: run Build app data.bat and Test documents search.bat first.")
    print(f"Making the clean GitHub copy in {CLEAN}")
    if CLEAN.exists():
        shutil.rmtree(CLEAN)
    CLEAN.mkdir()
    for name in FILES + [p.name for p in ROOT.glob("*.bat") if p.name != "Publish demo.bat"]:
        if (ROOT / name).exists():
            (CLEAN / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, CLEAN / name)
    for name in FOLDERS:
        if (ROOT / name).exists():
            shutil.copytree(ROOT / name, CLEAN / name, ignore=SKIP)
    # GitHub Actions looks for its instructions in .github/workflows/ (kept as ci.yml here: that folder is protected)
    (CLEAN / ".github" / "workflows").mkdir(parents=True)
    shutil.copy2(ROOT / "ci.yml", CLEAN / ".github" / "workflows" / "ci.yml")
    (CLEAN / "results").mkdir()
    for name in RESULTS:
        if (ROOT / "results" / name).exists():
            shutil.copy2(ROOT / "results" / name, CLEAN / "results" / name)
    for name in DATA_FILES:
        (CLEAN / "data" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DATA / name, CLEAN / "data" / name)

    # In the copy, the app data is meant to be shared: ignore only the big downloads
    lines = [line for line in (CLEAN / ".gitignore").read_text(encoding="utf-8").splitlines() if line.strip() != "data/"]
    lines += ["data/fdic/*", "!data/fdic/failures.csv", "data/docs/*.pdf", "data/docs/*.htm"]
    (CLEAN / ".gitignore").write_text("\n".join(lines) + "\n", encoding="utf-8")

    files = [p for p in CLEAN.rglob("*") if p.is_file()]
    private = [p for p in files if p.name in ("config.json", ".env", "secrets.toml") or {".venv", "logs"} & set(p.parts)]
    if private:
        raise SystemExit(f"Stopped: private files ended up in the copy: {private}")
    for path in files:  # belt and braces: no key anywhere in the text files
        if path.suffix in (".py", ".json", ".jsonl", ".md", ".toml", ".txt", ".bat", ".yml", ".sh"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            if re.search("AI" + r"za[0-9A-Za-z_\-]{20,}|hf" + r"_[A-Za-z0-9]{30,}", text):  # Google / Hugging Face keys
                raise SystemExit(f"Stopped: {path.name} looks like it contains an API key")
    big = [f"{p.relative_to(CLEAN)} ({p.stat().st_size / 1e6:.0f} MB)" for p in files if p.stat().st_size > 50e6]
    if big:
        raise SystemExit(f"Stopped: GitHub refuses files this big: {big}")
    print(f"  {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB, no keys, no .venv")
    print(f"\nDone. Upload the folder {CLEAN} to GitHub.")


if __name__ == "__main__":
    main()
