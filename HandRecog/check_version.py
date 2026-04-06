import mediapipe as mp
print("mediapipe version:", mp.__version__)
print("hasattr(mp, 'solutions'):", hasattr(mp, 'solutions'))
try:
    from mediapipe.tasks.python import vision
    print("Tasks API available")
except ImportError as e:
    print("Tasks API not available:", e)
