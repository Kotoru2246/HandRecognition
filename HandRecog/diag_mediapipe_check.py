import sys
import os

print("python exe:", sys.executable)

try:
    import mediapipe as mp
except Exception as e:
    print("mediapipe import error:", type(e).__name__, e)
    raise

mp_file = getattr(mp, "__file__", None)
print("mediapipe __file__:", mp_file)
mp_dir = os.path.dirname(mp_file) if mp_file else None
print("mediapipe package dir:", mp_dir)

found = False
if mp_dir and os.path.isdir(mp_dir):
    for root, _, files in os.walk(mp_dir):
        for f in files:
            if f.endswith(".task"):
                print("  .task:", os.path.join(root, f))
                found = True

    if not found:
        print("  No .task files found under mediapipe.")
    try:
        print("top-level contents:", os.listdir(mp_dir))
    except Exception:
        pass
else:
    print("mediapipe package directory not found")