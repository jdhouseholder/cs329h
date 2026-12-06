"""Record execution inputs and publish experiment artifacts atomically."""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path, value):
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as handle:
            json.dump(value, handle, indent=2, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def batch_source_files(inputs):
    """Map paths in the source archive to digests recorded by the final launcher."""
    files = {f"experiment/{name}": value for name, value in inputs["experiment_source_sha256"].items()}
    files.update(inputs["launcher_sha256"])
    for project, source in inputs["upstream"].items():
        files.update({f"{project}/{name}": value for name, value in source["source_sha256"].items()})
    return files


def freeze_batch_sources(batch, root, execution_inputs):
    """Save executable working-tree bytes, including local changes, before training."""
    files = batch_source_files(execution_inputs)
    for name in ("model-revisions.json", "upstream-sources.json", "requirements.txt", "requirements-vllm.txt",
                 "environment.freeze.txt", "environment.vllm.freeze.txt", "reproducibility/data-sha256.json"):
        files[name] = file_digest(root / name)
    path = batch / "source.zip"
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
        for name, expected in sorted(files.items()):
            content = (root / name).read_bytes()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"Source changed while preparing the batch: {name}")
            archive.writestr(name, content)
    return {"path": path.name, "sha256": file_digest(path)}


def verify_batch_sources(batch, plan):
    """Bind the archived executable bytes to every run's recorded inputs."""
    snapshot = plan["source_snapshot"]
    path = batch / "source.zip"
    if snapshot["path"] != path.name or not path.is_file() or file_digest(path) != snapshot["sha256"]:
        raise ValueError("Final batch source archive is missing or differs from the plan")
    with ZipFile(path) as archive:
        digests = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
    for spec in plan["runs"]:
        for name, expected in batch_source_files(spec["execution_inputs"]).items():
            if digests.get(name) != expected:
                raise ValueError(f"Archived source differs from the {spec['dataset']} plan: {name}")


def package_hashes(package):
    return {
        path.relative_to(package).as_posix(): file_digest(path)
        for path in sorted(package.rglob("*"))
        if path.is_file() and "__pycache__" not in path.relative_to(package).parts
        and path.suffix not in (".pyc", ".pyo")
    }


def vendored_sources(root, *, verify_imports=False):
    """Record upstream origins and hashes of the current package source files."""
    origins = json.loads((root / "upstream-sources.json").read_text())
    sources = {}
    for project, origin in origins.items():
        project_root = root / project
        package = project_root / origin["source_directory"]
        if not package.is_dir():
            raise FileNotFoundError(f"Bundled source is missing: {package}")
        files = package_hashes(package)
        if verify_imports:
            spec = importlib.util.find_spec(package.name)
            if spec is None or not spec.origin:
                raise ValueError(f"Cannot locate the installed {package.name} package")
            installed = Path(spec.origin).resolve().parent
            if installed != package.resolve() and package_hashes(installed) != files:
                raise ValueError(f"Imported {package.name} at {installed} differs from the bundled source at {package}")
        hashes = {f"{origin['source_directory']}/{name}": digest for name, digest in files.items()}
        for name in ("pyproject.toml", "setup.py", "setup.cfg"):
            if (project_root / name).is_file():
                hashes[name] = file_digest(project_root / name)
        sources[project] = {**origin, "source_sha256": hashes}
    return sources


def model_source(name):
    from experiment.models import local_model_path

    path = local_model_path(name)
    files = sorted(p for p in path.rglob("*") if p.is_file()
                   and p.suffix in {".json", ".safetensors", ".bin", ".model", ".txt", ".jinja", ".tiktoken"})
    if not files or not (path / "config.json").is_file():
        raise ValueError(f"Cannot fingerprint model assets in {path}")
    return {"path": str(path), "revision": path.name if path.parent.name == "snapshots" else None,
            "files_sha256": {p.relative_to(path).as_posix(): file_digest(p) for p in files}}


def runtime():
    import torch

    packages = {dist.metadata["Name"].lower().replace("_", "-"): dist.version
                for dist in importlib.metadata.distributions() if dist.metadata["Name"]}
    return {"python": list(sys.version_info[:3]), "packages": dict(sorted(packages.items())),
            "torch_cuda": torch.version.cuda}


def generation_runtime(config, root):
    if config.get("generation_backend", "transformers") != "vllm":
        return None
    python = Path(config.get("vllm_python", ".venv-vllm/bin/python")).expanduser()
    if not python.is_absolute():
        python = root / python
    script = (
        "import importlib.metadata as m,json,sys; "
        "print(json.dumps({'python':list(sys.version_info[:3]),"
        "'packages':dict(sorted((d.metadata['Name'].lower().replace('_','-'),d.version) "
        "for d in m.distributions() if d.metadata['Name']))}))"
    )
    try:
        result = subprocess.run([str(python), "-c", script], check=True, capture_output=True,
                                text=True, timeout=30)
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise ValueError(f"Cannot inspect vLLM runtime using {python}: {error}") from error


def execution_manifest(config, *, root, rollouts, dropped_ids):
    """Fingerprint inputs once before model startup, without loading tensors."""
    root = Path(root)
    experiment = {path.name: file_digest(path) for path in sorted(Path(__file__).parent.glob("*.py"))}
    upstream = vendored_sources(root, verify_imports=True) if (root / "upstream-sources.json").is_file() else {}
    models = {"reward": model_source(config["reward_model"])}
    if config.get("method") != "none":
        models["summarizer"] = model_source(config["summarizer"])
    return {"schema_version": 1, "runtime": runtime(), "models": models,
            "generation_runtime": generation_runtime(config, root),
            "rollout_sha256": json_digest({"rollout_ids": [[row.example_id for row in rows] for rows in rollouts],
                                           "dropped_train_ids": list(dropped_ids)}),
            "experiment_source_sha256": experiment, "upstream": upstream}
