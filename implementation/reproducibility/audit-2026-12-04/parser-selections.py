"""Count archived seed-42 selections whose text is not summarization guidance.

Run with any Python 3 and pass the implementation directory as the argument. No model
is loaded; the script only reads the three runs listed in plots/paper-runs.json.

Mechanical part. The legacy mode of experiment/reflection.py must reproduce every
logged extraction, because the archived runs used it. Its strict mode
(explicit-boundaries-v2), which rejects ambiguous reflection outputs, is then applied
to the source reflection of every selected instruction.

Judged part. NOT_GUIDANCE lists the selections whose text, as a whole, contains no
usable instructions for the summarizer: code, a diagram, an example or sample output,
commentary, a revision note, or a fragment. Guidance that only carries leftover
reflection text (labels, fences, closing commentary, an echoed input schema) is not
listed. On 2026-12-04 all 243 selected instructions were read in full against this
rule, and flagged or unsure cases were settled by reading each selection together with
its source reflection.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
import types

NOT_GUIDANCE = {
    "uf-p-2": {1: "flowchart", 24: "Python code", 25: "Python code", 26: "Python code",
               27: "Python code", 28: "Python code", 29: "Python code"},
    "uf-p-4": {23: "example comparison", 29: "truncated fragment", 65: "revision note",
               108: "commentary", 134: "sample summary", 141: "commentary"},
    "prism": {55: "example record"},
}
FENCE_LINE = re.compile(r"^[ \t]*(?:`{3,}|~{3,})")


def load_parser(root):
    """Execute the parser source without importing the experiment package."""
    module = types.ModuleType("reflection_parser")
    path = root / "experiment/reflection.py"
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    return module


def unfence(block):
    return None if block is None else "\n".join(block.split("\n")[1:-1]).strip()


def strict_outcome(parser, raw, text):
    block = parser.final_policy_block(raw, explicit_boundaries=True)
    return "rejected" if block is None else "same" if unfence(block) == text else "different"


def main():
    root = Path(sys.argv[1]).resolve()
    parser = load_parser(root)
    totals = Counter()
    for spec in json.loads((root / "plots/paper-runs.json").read_text())["runs"]:
        dataset, run = spec["dataset"], (root / "plots" / spec["path"]).resolve()
        rounds = json.loads((run / "metrics.json").read_text())["rounds"]
        sources, parsed = defaultdict(list), 0
        with (run / "generations.jsonl").open() as f:
            for line in f:
                if '"kind": "reflection"' not in line:
                    continue
                record = json.loads(line)
                if "final_policy" not in record:  # rejected before parsing: token cap or input length
                    continue
                parsed += 1
                assert parser.final_policy_block(record["raw_output"]) == record["final_policy"]
                if record["valid"]:
                    sources[unfence(record["final_policy"])].append(record["raw_output"])
        changed = [t for t, r in enumerate(rounds) if r["search"]["instruction_changed"]]
        text = {t: (run / f"instruction-{t}.txt").read_text().strip() for t in changed}
        outcome = {t: sorted({strict_outcome(parser, raw, text[t]) for raw in sources[text[t]]}) for t in changed}
        assert all(outcome.values()), "every selected instruction has a logged source reflection"
        final_round = changed[-1]
        final_text = (run / "selected-instruction.txt").read_text().strip()
        assert final_text == text[final_round] == (run / f"instruction-{len(rounds) - 1}.txt").read_text().strip()
        for raw in sources[final_text]:
            labels = list(parser._POLICY_LABEL.finditer(raw))
            after = [line for line in raw[labels[-1].end():].strip().split("\n") if not FENCE_LINE.match(line)]
            assert len(labels) == 1 and "\n".join(after).strip() == final_text
        assert outcome[final_round] == ["same"]
        flagged = NOT_GUIDANCE[dataset]
        for t, kind in sorted(flagged.items()):
            assert t in changed and t + 1 in changed and t != final_round  # replaced in the next round
            print(f"{dataset:7} round {t:3}  {kind:24} strict parser: {'/'.join(outcome[t])}")
        rejected = sum(outcome[t] == ["rejected"] for t in changed)
        flagged_rejected = sum(outcome[t] == ["rejected"] for t in flagged)
        print(f"{dataset:7} reflections parsed {parsed}; rounds {len(rounds)}; new selections {len(changed)}; "
              f"strict parser rejects the source of {rejected}; not guidance {len(flagged)} "
              f"({flagged_rejected} strict-rejected); final first selected in round {final_round}, strict parser: same\n")
        totals.update(new=len(changed), rejected=rejected, flagged=len(flagged), flagged_rejected=flagged_rejected)
    print(f"total: new selections {totals['new']}; strict parser rejects the source of {totals['rejected']}; "
          f"not guidance {totals['flagged']}, of which {totals['flagged_rejected']} strict-rejected")


if __name__ == "__main__":
    main()
