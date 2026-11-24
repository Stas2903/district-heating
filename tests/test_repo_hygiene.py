"""Guards against committing secrets or real data by accident."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".toml", ".txt", ".yml", ".yaml", ".csv", ".json", ".example", ".cfg", ".ini"}
KEY_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),  # Google API key
    re.compile(r"sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}"),  # Anthropic / OpenAI style keys
    re.compile(r"[A-Za-z0-9._%+-]+@(?!example\.com)[A-Za-z0-9.-]+\.[a-z]{2,}"),  # e-mail outside example.com
]


def _text_files():
    skip = {".venv", ".git", "outputs", "__pycache__", ".pytest_cache"}
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & skip):
            if p.suffix in TEXT_SUFFIXES or p.name.startswith(".env"):
                yield p


def test_env_example_has_only_placeholders():
    values = {}
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            k, v = line.split("=", 1)
            values[k] = v
    assert values["GEMINI_API_KEY"] == "YOUR_API_KEY"
    assert values["ARBITER_PROVIDER"] == "mock"


def test_no_key_or_email_patterns_in_repository():
    hits = []
    for path in _text_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in KEY_PATTERNS:
            hits += [f"{path.relative_to(ROOT)}: {m.group(0)[:8]}..." for m in pat.finditer(text)]
    assert hits == []


def test_data_folder_contains_only_the_labelled_synthetic_files():
    files = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "data").rglob("*") if p.is_file())
    assert files == ["data/synthetic/README.md", "data/synthetic/faults.csv", "data/synthetic/heating_synthetic.csv"]
    assert "synthetic" in (ROOT / "data/synthetic/README.md").read_text(encoding="utf-8").lower()
