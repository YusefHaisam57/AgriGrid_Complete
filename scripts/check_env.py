"""Run in ANY teammate's copy:  python scripts/check_env.py   -> must print SAME for every file, otherwise that copy trains on a different world."""
import hashlib, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ok = True
for line in open(os.path.join(ROOT, "ENV_FINGERPRINT.txt")):
    h, f = line.split(); p = os.path.join(ROOT, f)
    same = os.path.exists(p) and hashlib.sha256(open(p, "rb").read()).hexdigest() == h
    ok &= same; print("SAME " if same else "DIFFERENT", f)
sys.exit(0 if ok else 1)
