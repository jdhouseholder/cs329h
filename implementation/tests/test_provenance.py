import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiment.provenance import (
    atomic_json, execution_manifest, file_digest, freeze_batch_sources, generation_runtime, model_source,
    runtime, vendored_sources, verify_batch_sources,
)


class VendoredSourceTests(unittest.TestCase):
    def test_execution_rejects_a_different_import_even_with_identical_version_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            origin = {"plus": {"source_directory": "openrlhf"}}
            (root / "upstream-sources.json").write_text(json.dumps(origin))
            local, installed = root / "plus/openrlhf", root / "site-packages/openrlhf"
            for package in (local, installed):
                package.mkdir(parents=True)
                (package / "__init__.py").write_text("")
                (package / "model.py").write_text("value = 1\n")
            with patch("importlib.util.find_spec", return_value=SimpleNamespace(origin=str(installed / "__init__.py"))):
                self.assertEqual(vendored_sources(root, verify_imports=True), vendored_sources(root))
                (installed / "model.py").write_text("value = 2\n")
                with self.assertRaisesRegex(ValueError, "Imported openrlhf .* differs from the bundled source"):
                    execution_manifest({}, root=root, rollouts=[], dropped_ids=[])

    def test_source_hashes_work_without_git_and_capture_edits_and_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            origins = {"plus": {"repository": "https://example.com/plus.git", "commit": "a" * 40,
                                "source_directory": "openrlhf", "local_changes": []}}
            (root / "upstream-sources.json").write_text(json.dumps(origins))
            package = root / "plus/openrlhf"
            package.mkdir(parents=True)
            code = package / "model.py"
            code.write_text("original\n")
            (package / "prompt.txt").write_text("prompt\n")
            (root / "plus/pyproject.toml").write_text("[project]\n")

            before = vendored_sources(root)["plus"]
            self.assertEqual(before["commit"], origins["plus"]["commit"])
            self.assertEqual(before["source_sha256"]["openrlhf/model.py"],
                             hashlib.sha256(b"original\n").hexdigest())
            self.assertIn("openrlhf/prompt.txt", before["source_sha256"])
            self.assertIn("pyproject.toml", before["source_sha256"])

            (package / "__pycache__").mkdir()
            (package / "__pycache__/model.cpython-312.pyc").write_bytes(b"compiled")
            (package / "model.pyc").write_bytes(b"compiled")
            self.assertEqual(vendored_sources(root)["plus"], before)

            code.write_text("edited\n")
            (package / "new.py").write_text("new\n")
            (package / "prompt.txt").unlink()
            after = vendored_sources(root)["plus"]
            self.assertNotEqual(after["source_sha256"]["openrlhf/model.py"],
                                before["source_sha256"]["openrlhf/model.py"])
            self.assertIn("openrlhf/new.py", after["source_sha256"])
            self.assertNotIn("openrlhf/prompt.txt", after["source_sha256"])

    def test_missing_source_fails_instead_of_recording_empty_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "upstream-sources.json").write_text(json.dumps({"plus": {"source_directory": "openrlhf"}}))
            with self.assertRaisesRegex(FileNotFoundError, "Bundled source is missing"):
                vendored_sources(root)


class ExecutionProvenanceTests(unittest.TestCase):
    def test_final_batch_archives_uncommitted_source_and_checks_every_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = root / "batch"
            batch.mkdir()
            for name in ("experiment/run.py", "scripts/train.sh", "plus/openrlhf/model.py",
                         "upstream-sources.json", "model-revisions.json", "requirements.txt", "requirements-vllm.txt",
                         "environment.freeze.txt", "environment.vllm.freeze.txt", "reproducibility/data-sha256.json"):
                path = root / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text(name)
            inputs = {"experiment_source_sha256": {"run.py": file_digest(root / "experiment/run.py")},
                      "launcher_sha256": {"scripts/train.sh": file_digest(root / "scripts/train.sh")},
                      "upstream": {"plus": {"source_sha256": {"openrlhf/model.py": file_digest(root / "plus/openrlhf/model.py")}}}}
            snapshot = freeze_batch_sources(batch, root, inputs)
            run = {"dataset": "one", "execution_inputs": inputs}
            plan = {"source_snapshot": snapshot, "runs": [run]}
            (root / "experiment/run.py").write_text("later changes")
            verify_batch_sources(batch, plan)
            inputs["experiment_source_sha256"]["run.py"] = file_digest(root / "experiment/run.py")
            with self.assertRaisesRegex(ValueError, "experiment/run.py"):
                verify_batch_sources(batch, plan)
            (batch / snapshot["path"]).write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "source archive"):
                verify_batch_sources(batch, plan)

    def test_manifest_tracks_model_bytes_and_rollout_order_without_loading_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            weights = model / "model.safetensors"
            weights.write_bytes(b"fixture; not a model")
            config = {"method": "fixed", "summarizer": str(model), "reward_model": str(model)}
            rows = [[SimpleNamespace(example_id="a")], [SimpleNamespace(example_id="b")]]
            with patch("experiment.models.local_model_path", return_value=model), \
                    patch("experiment.provenance.runtime", return_value={"python": [3, 12, 0]}):
                before = execution_manifest(config, root=root, rollouts=rows, dropped_ids=["c"])
                reordered = execution_manifest(config, root=root, rollouts=list(reversed(rows)), dropped_ids=["c"])
                self.assertNotEqual(before["rollout_sha256"], reordered["rollout_sha256"])
                self.assertEqual(before["models"]["reward"], before["models"]["summarizer"])
                weights.write_bytes(b"changed fixture")
                self.assertNotEqual(before["models"]["reward"], model_source(str(model)))
            self.assertIn("run.py", before["experiment_source_sha256"])
            self.assertNotIn("recovery.py", before["experiment_source_sha256"])

    def test_generation_runtime_records_the_selected_interpreter(self):
        recorded = generation_runtime({"generation_backend": "vllm", "vllm_python": sys.executable}, Path.cwd())
        self.assertEqual(recorded["packages"], runtime()["packages"])
        self.assertEqual(recorded["python"], list(sys.version_info[:3]))

    def test_failed_json_publication_preserves_existing_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.json"
            atomic_json(path, {"rounds": [0]})
            original = path.read_bytes()
            with patch("experiment.provenance.os.replace", side_effect=OSError("storage failure")):
                with self.assertRaises(OSError):
                    atomic_json(path, {"rounds": [0, 1]})
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(path.parent.iterdir()), [path])
