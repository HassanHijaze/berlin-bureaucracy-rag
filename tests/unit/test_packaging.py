"""Tests that the Docker image and CI install the pinned CPU-only torch."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TORCH_FILE = "requirements-torch-cpu.txt"


def test_torch_file_pins_the_cpu_build():
    lines = (ROOT / TORCH_FILE).read_text(encoding="utf-8").splitlines()
    active = [
        line.strip() for line in lines if line.strip() and not line.startswith("#")
    ]

    assert "--index-url https://download.pytorch.org/whl/cpu" in active
    assert any(line.startswith("torch==") for line in active)


def test_main_requirements_do_not_pull_cuda_packages():
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()

    for name in ("torch", "nvidia", "triton"):
        assert name not in text


def test_docker_installs_cpu_torch_before_the_requirements():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert TORCH_FILE in text.split("COPY . .")[0]
    assert text.index(f"-r {TORCH_FILE}") < text.index("-r requirements.txt")


def test_ci_installs_cpu_torch_before_the_requirements():
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    assert text.index(f"pip install -r {TORCH_FILE}") < text.index(
        "pip install -r requirements.txt"
    )


def test_docker_image_uses_the_pinecone_reranker():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "ENV RERANKER=pinecone" in text.splitlines()


def test_settings_read_the_dot_env_file():
    from berlin_rag.config import ENV_FILE

    assert ENV_FILE == ROOT / ".env"


def test_dot_env_is_ignored_by_git_and_docker():
    for name in (".gitignore", ".dockerignore"):
        lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
        assert ".env" in lines, name
