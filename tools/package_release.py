"""Allowlist export: never package credentials, originals, or machine-specific environments."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FIXED = {"README.md", "requirements.txt", "requirements-lock.txt", "run.py", "start_local.ps1", ".env.example", "Dockerfile", ".dockerignore"}
PREFIXES = ("claimpoint/", "examples/", "tests/", "docs/", "tools/")
SUFFIXES = {".py", ".html", ".css", ".js", ".md", ".csv", ".json", ".txt", ".ps1"}


def build():
    dist = ROOT / "dist"; dist.mkdir(exist_ok=True)
    files = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        name = path.relative_to(ROOT).as_posix()
        if any(part.startswith(".") or part in {"__pycache__", "runtime", "archive", "originals", "dist"} for part in path.relative_to(ROOT).parts):
            if name not in {".env.example", ".dockerignore"}:
                continue
        allowed = name in FIXED or (name.startswith(PREFIXES) and path.suffix in SUFFIXES)
        verification = name.startswith("outputs/verification/") and path.suffix in {".csv", ".json", ".md"}
        if allowed or verification:
            files.append(path)
    package = dist / "ClaimPoint-v2-deploy.zip"
    manifest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("PACKAGE_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    summary = dict(filename=package.name, files=len(files), bytes=package.stat().st_size,
                   sha256=hashlib.sha256(package.read_bytes()).hexdigest(), secrets_included=False,
                   live_model_validation="pending", public_deployment="not_created")
    (dist / "release_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    build()
