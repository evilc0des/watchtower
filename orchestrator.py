import subprocess
import sys

steps = [
    ["python", "fundamentals_fetch.py"],
    ["python", "bias_compute.py"],
]

def main():
    for cmd in steps:
        print(f"-> Running: {' '.join(cmd)}")
        p = subprocess.run(cmd)
        if p.returncode != 0:
            sys.exit(p.returncode)
    print("[DONE] Fundamentals updated and bias JSON generated.")

if __name__ == "__main__":
    main()
