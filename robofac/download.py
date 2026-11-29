"""Download the RoboFAC files used here (about 85 MB) from Hugging Face.

Recorded trajectories (.h5 + .json) for six ManiSkill tasks, plus the QA files
with the dataset's failure labels and explanations. Videos are not downloaded.

    python -m robofac.download --to K:/llm/robofac
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

REPO = "MINT-SJTU/RoboFAC-dataset"
TASKS = ("PickCube-v1", "StackCube-v1", "PushCube-v1", "PullCube-v1", "PullCubeTool-v1", "LiftPegUpright-v1")


def tree(path: str) -> list[dict]:
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/main/{urllib.parse.quote(path)}?recursive=true"
    with urllib.request.urlopen(url) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--to", type=Path, required=True)
    args = parser.parse_args()
    files = [item["path"] for task in TASKS for item in tree(f"simulation_data/{task}")
             if item["type"] == "file" and item["path"].endswith((".h5", ".json"))]
    files += [item["path"] for item in tree("test_qa_sim") if item["type"] == "file"]
    files.append("training_qa.json")
    for number, path in enumerate(files, start=1):
        target = args.to.joinpath(*path.split("/"))
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/{REPO}/resolve/main/{urllib.parse.quote(path)}", target)
        print(f"{number}/{len(files)} {path}")
    print(f"{len(files)} files in {args.to}")


if __name__ == "__main__":
    main()
