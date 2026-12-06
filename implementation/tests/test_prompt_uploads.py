"""Check live prompt artifacts against a local MLflow store."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mlflow import MlflowClient

spec = importlib.util.spec_from_file_location(
    "upload_prompts", Path(__file__).resolve().parents[1] / "scripts/upload-prompts.py")
uploader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(uploader)


class PromptUploadTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict("os.environ", {"MLFLOW_ALLOW_FILE_STORE": "true"}))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.output = self.root / "training"
        self.output.mkdir()
        self.client = MlflowClient(tracking_uri=(self.root / "mlflow").as_uri())
        experiment = self.client.create_experiment("prompts")
        self.run_id = self.client.create_run(experiment, tags={"output": str(self.output)}).info.run_id
        self.state = {}

    def selection(self, index, instruction):
        directory = self.output / f"gepa-round-{index}"
        directory.mkdir(exist_ok=True)
        (directory / "candidates.json").write_text(json.dumps([
            {"summary_instructions": "Seed."}, {"summary_instructions": instruction},
            {"summary_instructions": "Unselected candidate."},
        ]))
        (self.output / f"search-{index}.json").write_text(json.dumps({"selected_candidate": 1}))

    def artifact(self, name):
        return Path(self.client.download_artifacts(self.run_id, name)).read_text()

    def upload(self):
        return uploader.upload_selected_prompts(self.client, self.run_id, self.output, self.state)

    def test_selected_prompt_is_visible_before_training_or_round_metrics_finish(self):
        self.selection(0, "Compare each historical pair.")
        self.assertEqual(self.upload(), 1)
        self.assertFalse((self.output / "instruction-0.txt").exists())
        self.assertEqual(self.artifact("prompts/round-001.txt"), "Compare each historical pair.\n")
        self.assertEqual(self.artifact("prompts/latest.txt"), "Compare each historical pair.\n")
        self.assertEqual(json.loads(self.artifact("prompts/latest.json"))["round"], 1)
        remote = self.client.get_run(self.run_id)
        self.assertEqual(remote.info.status, "RUNNING")
        self.assertEqual(remote.data.tags["selected_prompt_round"], "1")

    def test_backfill_is_ordered_and_unchanged_prompt_still_advances_the_round(self):
        self.selection(2, "Compare choices.")
        self.selection(0, "Earlier prompt.")
        self.selection(1, "Compare choices.")
        self.assertEqual(self.upload(), 3)
        self.assertEqual(json.loads(self.artifact("prompts/latest.json"))["round"], 3)
        with patch.object(self.client, "log_text", wraps=self.client.log_text) as send:
            self.assertEqual(self.upload(), 0)
            send.assert_not_called()
            self.selection(3, "Compare choices.")
            self.assertEqual(self.upload(), 1)
            self.assertEqual(send.call_count, 2)
        self.assertEqual(json.loads(self.artifact("prompts/latest.json"))["round"], 4)

    def test_incomplete_search_is_not_mistaken_for_a_selected_candidate(self):
        directory = self.output / "gepa-round-0"
        directory.mkdir()
        (directory / "candidates.json").write_text('[{"summary_instructions": "Provisional."}]')
        self.assertEqual(self.upload(), 0)
        (self.output / "search-0.json").write_text('{"selected_candidate":')
        self.assertEqual(self.upload(), 0)
        self.selection(0, "Committed prompt.")
        self.assertEqual(self.upload(), 1)
        self.assertEqual(self.artifact("prompts/latest.txt"), "Committed prompt.\n")

    def test_failed_latest_upload_is_retried_without_closing_the_run(self):
        self.selection(0, "Compare choices.")
        original = self.client.log_text

        def fail_latest(run_id, text, name):
            if name == "prompts/latest.txt":
                raise TimeoutError()
            return original(run_id, text, name)

        with patch.object(self.client, "log_text", side_effect=fail_latest), self.assertRaises(TimeoutError):
            self.upload()
        self.assertNotIn("latest", self.state)
        self.upload()
        self.assertEqual(self.artifact("prompts/latest.txt"), "Compare choices.\n")
        self.assertEqual(self.client.get_run(self.run_id).info.status, "RUNNING")


if __name__ == "__main__":
    unittest.main()
