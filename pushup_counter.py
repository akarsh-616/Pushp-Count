"""
Push-up counter that tracks both arms.

Install:  pip install "mediapipe==0.10.21" opencv-python
          (use Python 3.9 to 3.12; newer MediaPipe releases dropped mp.solutions)
Run:      python pushup_counter.py              (webcam)
          python pushup_counter.py video.mp4    (video file)
Start screen: + / - set the goal, ] / [ set the seconds allowed per rep,
              ENTER starts with the goal, N starts with no goal.
Keys:     q = quit, r = reset, g = back to the start screen

Best camera position: low, in front of you and slightly to one side,
with both arms (and ideally hips) in the picture.
"""
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave

# ---------------- Settings ----------------
UP_ANGLE = 150          # elbows straighter than this = top position
DOWN_ANGLE = 110         # elbows bent more than this = bottom position
MIN_VISIBILITY = 0.5    # ignore joints the model is unsure about
REQUIRE_BOTH_ARMS = True  # set False to allow a pure side view
HOLD_FRAMES = 1         # a position must last this many frames to count
SMOOTHING = 0.8         # 0 to 1; higher reacts faster but jitters more

# MediaPipe landmark numbers
LEFT_ARM = (11, 13, 15)     # shoulder, elbow, wrist
RIGHT_ARM = (12, 14, 16)
LEFT_BODY = (11, 23, 25)    # shoulder, hip, knee
RIGHT_BODY = (12, 24, 26)


# ======== APP LOGIC (no camera or drawing code here) ========
def joint_angle(a, b, c):
    """Angle at point b (0 to 180 degrees). Points are (x, y, z)."""
    v1 = [p - q for p, q in zip(a, b)]
    v2 = [p - q for p, q in zip(c, b)]
    size = math.hypot(*v1) * math.hypot(*v2)
    if size == 0:
        return 180.0
    cos = sum(p * q for p, q in zip(v1, v2)) / size
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


class PushUpCounter:
    """Feed it one frame of landmarks at a time with update()."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.count = 0
        self.stage = None       # None -> "up" -> "down" -> "up" (+1)
        self.feedback = "Get into push-up position"
        self.depth = 0          # 0 = arms straight, 100 = full depth
        self.angles = {"L": None, "R": None}
        self._pending = None
        self._frames = 0

    def _pause(self, message):
        """Bad position: drop the current rep so it can't be counted."""
        self.stage = None
        self._pending, self._frames = None, 0
        self.depth = 0
        self.angles = {"L": None, "R": None}
        self.feedback = message

    def _held(self, position):
        if position != self._pending:
            self._pending, self._frames = position, 0
        self._frames += 1
        return self._frames >= HOLD_FRAMES

    def update(self, points, image_points, visibility):
        """
        points:       33 (x, y, z) world landmarks, used for angles
        image_points: 33 (x, y) screen landmarks, y grows downward
        visibility:   33 values from 0 to 1
        """
        def seen(ids):
            return all(visibility[i] >= MIN_VISIBILITY for i in ids)

        arms = {side: ids for side, ids in (("L", LEFT_ARM), ("R", RIGHT_ARM))
                if seen(ids)}
        if len(arms) < (2 if REQUIRE_BOTH_ARMS else 1):
            return self._pause("Show both arms" if REQUIRE_BOTH_ARMS
                               else "Show your arm")

        # Hands must be below the shoulders (rejects overhead movements)
        if any(image_points[w][1] <= image_points[s][1]
               for s, _, w in arms.values()):
            return self._pause("Hands on the floor")

        # Body checks, only when hips/knees are actually visible
        for shoulder, hip, knee in (LEFT_BODY, RIGHT_BODY):
            if seen((shoulder, hip)):
                dx, dy, dz = (points[hip][i] - points[shoulder][i]
                              for i in range(3))
                if abs(dy) > 0.8 * math.hypot(dx, dy, dz):
                    return self._pause("Get into push-up position")
                if seen((knee,)) and joint_angle(
                        points[shoulder], points[hip], points[knee]) < 145:
                    return self._pause("Keep your body straight")

        for side in ("L", "R"):
            if side not in arms:
                self.angles[side] = None
                continue
            new = joint_angle(*(points[i] for i in arms[side]))
            old = self.angles[side]
            self.angles[side] = new if old is None else old + SMOOTHING * (new - old)

        values = [a for a in self.angles.values() if a is not None]
        least_bent = max(values)    # both arms must reach the bottom
        most_bent = min(values)     # both arms must reach the top
        ratio = (UP_ANGLE - least_bent) / (UP_ANGLE - DOWN_ANGLE)
        self.depth = int(100 * max(0.0, min(1.0, ratio)))

        if most_bent >= UP_ANGLE:
            if self._held("up"):
                if self.stage == "down":
                    self.count += 1
                self.stage = "up"
                self.feedback = "Go down"
        elif least_bent <= DOWN_ANGLE:
            if self.stage and self._held("down"):
                self.stage = "down"
                self.feedback = "Push up"
        else:
            self._pending, self._frames = None, 0
            if self.stage == "up":
                self.feedback = "Lower"
            elif self.stage == "down":
                self.feedback = "All the way up"

        if self.stage is None:
            self.feedback = "Straighten both arms to start"


# ======== GOAL AND STREAK (reusable in an app) ========
class Session:
    """goal = None means just count. max_gap = seconds allowed between reps."""

    def __init__(self, goal=None, max_gap=5):
        self.goal, self.max_gap = goal, max_gap
        self.streak, self.last = 0, None
        self.cheer_until = 0

    def time_left(self, now):
        if self.last is None:
            return 0
        return max(0, self.max_gap - (now - self.last))

    def tick(self, now):
        if self.streak and self.time_left(now) == 0:
            self.streak = 0

    def rep(self, now):
        """Call once per push-up. Returns "beep" or "cheer"."""
        self.tick(now)
        self.streak += 1
        self.last = now
        if self.goal and self.streak % self.goal == 0:
            self.cheer_until = now + 3
            return "cheer"
        return "beep"


# ======== SOUND (made by the program, no sound files needed) ========
def make_wav(name, notes):
    path = os.path.join(tempfile.gettempdir(), f"pushup_{name}.wav")
    rate, data = 44100, bytearray()
    for freq, secs in notes:
        n = int(rate * secs)
        for i in range(n):
            fade = min(1, i / 300, (n - i) / 300)
            value = int(22000 * fade * math.sin(2 * math.pi * freq * i / rate))
            data += struct.pack("<h", value)
    with wave.open(path, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(bytes(data))
    return path


SOUNDS = {"beep": [(1000, 0.15)],
          "cheer": [(523, .12), (659, .12), (784, .12), (1047, .2),
                    (784, .1), (1047, .4)]}


def play(path):
    """Plays without freezing the video."""
    if sys.platform == "win32":
        import winsound
        winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        return
    for player in ("paplay", "pw-play", "aplay", "afplay"):
        if shutil.which(player):
            subprocess.Popen([player, path], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return
    print("\a", end="", flush=True)


# ======== SCREEN (OpenCV) ========
def draw_skeleton(cv2, img, pts, visibility, scale):
    """Arm - shoulders - arm only. No lines down to the legs."""
    bones = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
    thick = max(2, int(4 * scale))
    for a, b in bones:
        if visibility[a] >= MIN_VISIBILITY and visibility[b] >= MIN_VISIBILITY:
            cv2.line(img, pts[a], pts[b], (255, 255, 255), thick, cv2.LINE_AA)
    for i in (11, 12, 13, 14, 15, 16):
        if visibility[i] >= MIN_VISIBILITY:
            cv2.circle(img, pts[i], max(4, int(7 * scale)), (0, 140, 255),
                       cv2.FILLED, cv2.LINE_AA)


def put(cv2, img, msg, x, y, size, color=(255, 255, 255), bold=2, centre=False):
    font = cv2.FONT_HERSHEY_DUPLEX
    thick = max(1, int(bold))
    if centre:
        x -= cv2.getTextSize(msg, font, size, thick)[0][0] // 2
    cv2.putText(img, msg, (int(x), int(y)), font, size, (0, 0, 0),
                thick + 3, cv2.LINE_AA)
    cv2.putText(img, msg, (int(x), int(y)), font, size, color, thick, cv2.LINE_AA)


def shade(cv2, img, p1, p2, alpha=0.6):
    layer = img.copy()
    cv2.rectangle(layer, p1, p2, (40, 25, 20), -1)
    cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, img)


def draw_setup(cv2, img, goal, gap, k):
    h, w = img.shape[:2]
    cx = w // 2
    shade(cv2, img, (0, 0), (w, h), 0.7)
    put(cv2, img, "READY TO TRAIN?", cx, h * .18, 1.2 * k, (0, 220, 255), 2 * k, True)
    put(cv2, img, f"Goal: {goal} push-ups", cx, h * .38, 1.0 * k, bold=2 * k, centre=True)
    put(cv2, img, "+ / -  to change", cx, h * .46, .6 * k, centre=True)
    put(cv2, img, f"Max {gap} sec between reps", cx, h * .60, .8 * k, centre=True)
    put(cv2, img, "] / [  to change", cx, h * .68, .6 * k, centre=True)
    put(cv2, img, "ENTER = start with goal", cx, h * .83, .7 * k, (0, 255, 0), centre=True)
    put(cv2, img, "N = no goal, just count", cx, h * .91, .7 * k, centre=True)


def draw_ui(cv2, img, counter, session, k, now):
    h, w = img.shape[:2]
    green, yellow = (80, 255, 80), (0, 220, 255)
    shade(cv2, img, (0, 0), (w, int(95 * k)))
    shade(cv2, img, (0, h - int(80 * k)), (w, h))

    put(cv2, img, str(counter.count), 20 * k, 72 * k, 2.4 * k, green, 4 * k)
    put(cv2, img, "PUSH-UPS", 140 * k, 40 * k, .6 * k)
    if session.goal:
        done = session.streak % session.goal
        if session.streak and done == 0:
            done = session.goal
        x1, x2 = int(140 * k), w - int(20 * k)
        y1, y2 = int(52 * k), int(70 * k)
        cv2.rectangle(img, (x1, y1), (x2, y2), (90, 90, 90), -1)
        cv2.rectangle(img, (x1, y1), (x1 + (x2 - x1) * done // session.goal, y2), yellow, -1)
        put(cv2, img, f"Goal streak {done}/{session.goal}", x1, 90 * k, .5 * k)
        left = session.time_left(now)
        if session.streak:
            put(cv2, img, f"{left:.0f}s", w - 60 * k, 40 * k, .8 * k,
                green if left > 2 else (60, 60, 255))

    # Depth bar
    top, bottom = int(120 * k), h - int(110 * k)
    fill = bottom - (bottom - top) * counter.depth // 100
    x1, x2 = w - int(40 * k), w - int(18 * k)
    cv2.rectangle(img, (x1, fill), (x2, bottom),
                  green if counter.depth >= 100 else yellow, -1)
    cv2.rectangle(img, (x1, top), (x2, bottom), (255, 255, 255), 2)

    put(cv2, img, counter.feedback, w // 2, h - 45 * k, .8 * k, centre=True)
    angles = "  ".join(f"{side}: {'--' if a is None else int(a)}"
                       for side, a in counter.angles.items())
    put(cv2, img, angles, w // 2, h - 14 * k, .5 * k, centre=True)

    if now < session.cheer_until:
        for i in range(70):   # confetti
            x = (i * 137) % w
            y = int(i * 89 + now * (150 + i % 5 * 40)) % h
            colour = [(0, 220, 255), (80, 255, 80), (255, 120, 255), (255, 200, 0)][i % 4]
            cv2.circle(img, (x, y), int(5 * k), colour, -1)
        put(cv2, img, "GOAL SMASHED!", w // 2, h // 2, 1.6 * k, yellow, 3 * k, True)
    elif session.streak >= 3:
        word = ["Nice rhythm!", "Keep going!", "You are strong!"][session.streak // 3 % 3]
        put(cv2, img, word, w // 2, 130 * k, .8 * k, yellow, centre=True)


def run(source=0):
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Could not open video source: {source}")

    sounds = {name: make_wav(name, notes) for name, notes in SOUNDS.items()}
    counter = PushUpCounter()
    session = None          # None = start screen
    goal, gap = 10, 5
    window = "Push-up Counter"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    with mp.solutions.pose.Pose(model_complexity=1,
                                min_detection_confidence=0.5,
                                min_tracking_confidence=0.5) as pose:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            h, w = img.shape[:2]
            k = max(0.5, min(w / 640, h / 480))
            now = time.monotonic()

            if session:
                results = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if results.pose_landmarks:
                    lms = results.pose_landmarks.landmark
                    visibility = [p.visibility for p in lms]
                    pts = [(int(p.x * w), int(p.y * h)) for p in lms]
                    world = [(p.x, p.y, p.z)
                             for p in results.pose_world_landmarks.landmark]
                    before = counter.count
                    counter.update(world, pts, visibility)
                    if counter.count > before:
                        play(sounds[session.rep(now)])
                    draw_skeleton(cv2, img, pts, visibility, k)
                else:
                    counter._pause("No person detected")
                session.tick(now)

            if source == 0:
                img = cv2.flip(img, 1)
            if session:
                draw_ui(cv2, img, counter, session, k, now)
            else:
                draw_setup(cv2, img, goal, gap, k)
            cv2.imshow(window, img)

            key = cv2.waitKey(10) & 0xFF
            if key == ord("q"):
                break
            if session is None:
                if key in (ord("+"), ord("=")):
                    goal += 1
                elif key == ord("-"):
                    goal = max(1, goal - 1)
                elif key == ord("]"):
                    gap += 1
                elif key == ord("["):
                    gap = max(2, gap - 1)
                elif key in (13, 10, ord("n")):
                    counter.reset()
                    session = Session(None if key == ord("n") else goal, gap)
                    play(sounds["beep"])
            elif key == ord("r"):
                counter.reset()
                session = Session(session.goal, session.max_gap)
            elif key == ord("g"):
                session = None

    cap.release()
    cv2.destroyAllWindows()
    print(f"Total push-ups: {counter.count}")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else 0)
