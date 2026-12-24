"""Second opinion on the ANN: does the finger shape match the gesture?

The ANN was trained on 10 postures and always picks one of them, even for a
hand shape it has never seen. A command is accepted only if the fingers agree.
"""
import math

EXTENDED = 1.15  # ratio above this: finger is straight
FOLDED = 1.0     # ratio below this: finger is curled

# True = must be straight, False = must be curled, missing = either is fine
PATTERNS = {
    "b": {"index": True, "middle": True, "ring": True, "pinky": True},
    "c": {"index": True, "middle": True, "ring": False, "pinky": False},
    "h": {"thumb": True, "index": True, "middle": False,
          "ring": False, "pinky": False},
}

# finger -> (tip, middle joint, reference point) as MediaPipe landmark numbers
FINGERS = {
    "thumb": (4, 2, 17),
    "index": (8, 6, 0),
    "middle": (12, 10, 0),
    "ring": (16, 14, 0),
    "pinky": (20, 18, 0),
}


def matches_shape(gesture, landmarks):
    pattern = PATTERNS.get(gesture)
    if pattern is None:
        return False

    def distance(a, b):
        return math.hypot(landmarks[a].x - landmarks[b].x,
                          landmarks[a].y - landmarks[b].y)

    for finger, straight in pattern.items():
        tip, joint, base = FINGERS[finger]
        ratio = distance(tip, base) / max(distance(joint, base), 1e-6)
        if straight and ratio < EXTENDED:
            return False
        if not straight and ratio > FOLDED:
            return False
    return True
