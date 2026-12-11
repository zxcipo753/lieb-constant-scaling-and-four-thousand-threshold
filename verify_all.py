#!/usr/bin/env python3
"""Run all five standalone rational verification modules."""
from pathlib import Path
import ast
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    ("Threshold N_1 = 4,379 (unified scaling, cycles, moments, JM, width)",
     ROOT / "scripts" / "verify_threshold_4379.py"),
    ("Middle window 212..4,378 (Durfee 14 from 337, order 212, rank, F<=1)",
     ROOT / "scripts" / "verify_middle_window.py"),
    ("Constant scaling (8, 1/80) & rank-3 K=4 converse obstruction",
     ROOT / "scripts" / "verify_scaling_and_obstructions.py"),
    ("Spectral-diameter cycle sieve, Walsh 6-cycle, standalone 250,000 & 57,600",
     ROOT / "scripts" / "verify_cycle_and_walsh.py"),
    ("Marked Pieri width 33/10, product marginals, Durfee 14-16 & downdates",
     ROOT / "scripts" / "verify_width_and_marginals.py"),
]


def check_ast(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    if asserts:
        raise RuntimeError(f"Forbidden assert statements in {path.name}: {asserts}")


def main() -> None:
    for label, script in SCRIPTS:
        check_ast(script)
        print(f"=== {label} ({script.name}) ===", flush=True)
        flags = ["-W", "error", "-I", "-B"]
        if not __debug__:
            flags.append("-O")
        proc = subprocess.run(
            [sys.executable, *flags, str(script)],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"{script.name} failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
        print(proc.stdout.rstrip(), flush=True)
    print("ALL 5 VERIFICATION MODULES PASSED (0 AST asserts).", flush=True)


if __name__ == "__main__":
    main()
