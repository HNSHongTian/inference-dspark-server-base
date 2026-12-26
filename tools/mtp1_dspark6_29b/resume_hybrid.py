"""Recheck saved target/MTP/DSpark outputs, then run only the hybrid engine."""
import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

from e2e import Run, require


class Resume(Run):
    def generate(self, mode):
        if mode == "hybrid":
            return super().generate(mode)
        source = self.args.previous / f"{mode}.json"
        data = json.loads(source.read_text())
        require(data["mode"] == mode, f"Wrong mode in {source}")
        for key in ("model", "tp", "tokens", "prompt"):
            require(data[key] == getattr(self.args, key), f"Mismatch in {source}: {key}")
        if mode == "dspark":
            require(data["draft"] == self.args.draft, f"Draft mismatch in {source}")
        shutil.copyfile(source, self.out / source.name)
        self.log(f"Rechecking existing {source}, no new {mode} inference")
        return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    prev = parser.parse_args().previous.resolve()
    cfg = json.loads((prev / "args.json").read_text())
    if "," in os.getenv("LOCAL_RANK", ""):
        del os.environ["LOCAL_RANK"]
    cfg.update(previous=prev, continue_after_dspark_diff=True,
               out=prev.parent / f"hybrid_recheck_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}")
    print("Results:", cfg["out"], flush=True)
    return Resume(argparse.Namespace(**cfg)).run()


if __name__ == "__main__":
    sys.exit(main())
