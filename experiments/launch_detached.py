#!/usr/bin/env python3
"""Start an experiment script in its own session (survives closing the terminal or Claude Code)
under `caffeinate -ims`, which keeps the Mac from idle/system sleep until it exits.

    python3 experiments/launch_detached.py                               # run_mobilenet_v2.sh
    python3 experiments/launch_detached.py experiments/run_suda_v2.sh
"""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
script = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else root / "experiments" / "run_mobilenet_v2.sh"
(root / "logs").mkdir(exist_ok=True)
out = open(root / "logs" / "launcher.out", "a")
p = subprocess.Popen(["caffeinate", "-ims", "bash", str(script)],
                     cwd=root, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                     start_new_session=True)  # setsid: no controlling terminal, not killed with the parent
(root / "logs" / "launcher.pid").write_text(f"{p.pid}\n")
print(f"started {script.name} under caffeinate, pid {p.pid}; progress: logs/")
