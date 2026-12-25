"""
Workout trainer: push-ups, squats and lunges with a 30-day tracker.

Install:  pip install "mediapipe==0.10.21" opencv-python   (Python 3.9-3.12)
Run:      python workout_trainer.py
Controls: click the tiles. In a workout: b = back, r = restart, q = quit
"""
import datetime
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MIN_VISIBILITY = 0.5
SMOOTHING = 0.8
DAILY_GOAL = {"push": 30, "legs": 30}   # reps per day for the 30-day tracker
SAVE_FILE = os.path.join(os.path.expanduser("~"), ".workout_log.json")

# ======== EXERCISES ========
# up/down = joint angles. hard = fewer reps. torso = largest allowed uprightness
# (1 = skip). line = body must be straight. hands = (min, max) x shoulder width.
# Add a new exercise by adding one entry. A new section needs a SECTIONS entry.
def ex(name, icon, down=110, up=150, hard=False, torso=.8, line=True,
       hands=None, kind="push", tip=""):
    return dict(name=name, icon=icon, down=down, up=up, hard=hard, torso=torso,
                line=line, hands=hands, kind=kind, tip=tip)

SECTIONS = {
    "push": ("PUSH-UPS", [
        ex("Normal", "flat", tip="Hands under shoulders"),
        ex("Diamond", "diamond", hard=True, hands=(0, .7), tip="Index fingers and thumbs touch"),
        ex("Wide Arm", "wide", hands=(1.5, 9), tip="Hands well outside shoulders"),
        ex("Close Grip", "close", hands=(.5, 1.15), tip="Elbows close to ribs"),
        ex("Clapping", "clap", down=115, hard=True, tip="Push hard, clap, land softly"),
        ex("Spiderman", "spider", hard=True, line=False, tip="Knee to elbow as you lower"),
        ex("Incline", "incline", torso=.92, tip="Hands on a bench"),
        ex("Decline", "decline", hard=True, tip="Feet on a bench"),
        ex("Superman", "super", down=120, hard=True, line=False, tip="Advanced: use a soft mat"),
        ex("Pike", "pike", hard=True, torso=1, line=False, tip="Hips high, head toward floor"),
    ]),
    "legs": ("SQUATS & LEGS", [
        ex("Normal Squat", "squat", down=100, up=160, kind="squat", tip="Feet shoulder width"),
        ex("Wide Squat", "sumo", down=105, up=160, kind="squat", tip="Feet wide, toes out"),
        ex("Lunges", "lunge", down=105, up=155, kind="lunge", tip="Step forward, both knees bend"),
    ]),
}
# level: (sets, reps, rest seconds)
LEVELS = {"Beginner": (2, 8, 60), "Intermediate": (3, 12, 45), "Advanced": (4, 15, 30)}


def plan(exercise, level):
    sets, reps, rest = LEVELS[level]
    return sets, max(3, round(reps * .6)) if exercise["hard"] else reps, rest


# ======== REP COUNTER ========
def joint_angle(a, b, c):
    """Angle at point b (0 to 180 degrees). Points are (x, y, z)."""
    v1 = [p - q for p, q in zip(a, b)]
    v2 = [p - q for p, q in zip(c, b)]
    size = math.hypot(*v1) * math.hypot(*v2)
    if size == 0:
        return 180.0
    cos = sum(p * q for p, q in zip(v1, v2)) / size
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


# ======== STRICTNESS (tune these from your testing) ========
# hands = wrist gap / shoulder width. feet = ankle gap / hip width.
HANDS = {"Normal": (1.1, 1.8), "Diamond": (0, .75), "Wide Arm": (1.7, 9),
         "Close Grip": (.65, 1.2), "Incline": (.9, 2), "Decline": (.9, 2)}
CLAP_GAP, TUCK_GAP, REACH_ANGLE = .5, 1.3, 135
SIDE_FEET = {"Normal Squat": (0, 2.3), "Wide Squat": (2.3, 9), "Lunges": (0, 2.5)}
LUNGE_STEP, SQUAT_STEP = 1.8, 1.4     # front-to-back foot gap
GRACE = 12                            # unclear frames tolerated mid-rep


class RepCounter:
    def __init__(self, cfg):
        self.cfg, self.count, self.misses = cfg, 0, 0
        self.stage, self.depth, self.angle = None, 0, None
        self.feedback, self.reading, self.vis = "Get into position", "", None
        self.clear()

    def clear(self):
        self.seen_data = {}
        self.clapped = self.tucked = self.reached = False

    def note(self, key, value):
        self.seen_data.setdefault(key, []).append(value)

    def mid(self, key):
        v = sorted(self.seen_data.get(key, []))
        return v[len(v) // 2] if v else None

    def pause(self, message):
        self.misses += 1
        if self.misses < GRACE and self.stage:
            return          # short flicker: keep the rep alive
        self.stage, self.depth, self.angle = None, 0, None
        self.feedback = message
        self.clear()

    def wrong(self):
        """Why this rep is not the chosen exercise, or None if it is."""
        name, kind = self.cfg["name"], self.cfg["kind"]
        if kind == "push":
            if name == "Clapping":
                return None if self.clapped else "no clap seen"
            if name == "Spiderman":
                return None if self.tucked else "bring knee to elbow"
            if name == "Superman":
                return None if self.reached else "reach arms forward"
            if self.clapped and name != "Diamond":
                return "that was a clap push-up"
            if self.tucked:
                return "that was a spiderman push-up"
            width, limits = self.mid("hands"), HANDS.get(name)
            if limits and width is not None:
                if width < limits[0]:
                    return "hands too close"
                if width > limits[1]:
                    return "hands too wide"
            slope = self.mid("slope")
            if name in ("Incline", "Decline") and slope is None:
                return "show your feet"
            if slope is not None:
                if name == "Incline" and slope < .4:
                    return "raise your hands on a bench"
                if name == "Decline" and slope > .12:
                    return "raise your feet on a bench"
                if name == "Normal" and not -.05 < slope < .5:
                    return "keep hands and feet on the floor"
            return None
        step, side = self.mid("step"), self.mid("side")
        if step is None:
            return "show your feet"
        if name == "Lunges":
            if step < LUNGE_STEP:
                return "step forward, not sideways"
            if self.mid("back") > 135:
                return "bend the back knee too"
        elif step > SQUAT_STEP:
            return "keep feet side by side"
        low, high = SIDE_FEET[name]
        if side < low:
            return "feet wider"
        if side > high:
            return "feet closer"

    def update(self, pts, img_pts, vis):
        """pts: 33 world (x,y,z). img_pts: 33 screen (x,y). vis: 33 values."""
        c, push = self.cfg, self.cfg["kind"] == "push"
        name = c["name"]
        if self.vis is None:
            self.vis = list(vis)
        vis = self.vis = [o + .4 * (n - o) for o, n in zip(self.vis, vis)]
        seen = lambda *ids: all(vis[i] >= MIN_VISIBILITY for i in ids)
        limbs = ((11, 13, 15), (12, 14, 16)) if push else ((23, 25, 27), (24, 26, 28))
        good = [ids for ids in limbs if seen(*ids)]
        if len(good) < (2 if push or name == "Lunges" else 1):
            return self.pause("Show both arms" if push else "Show your legs")
        flying = name in ("Clapping", "Superman") and self.stage
        if push:
            if not flying and any(img_pts[w][1] <= img_pts[a][1] for a, _, w in good):
                return self.pause("Hands below shoulders")
            for a, hip, knee in ((11, 23, 25), (12, 24, 26)):
                if seen(a, hip):
                    d = [pts[hip][i] - pts[a][i] for i in range(3)]
                    if c["torso"] < 1 and abs(d[1]) > c["torso"] * math.hypot(*d):
                        return self.pause("Get into push-up position")
                    if seen(knee):
                        bend = joint_angle(pts[a], pts[hip], pts[knee])
                        if c["line"] and bend < 140:
                            return self.pause("Keep your body straight")
                        if name == "Pike" and bend > 125:
                            return self.pause("Lift your hips higher")
        self.misses = 0

        angles = [joint_angle(*(pts[i] for i in ids)) for ids in good]
        low = min(angles) if c["kind"] == "lunge" else max(angles)
        high = min(angles)
        self.angle = low if self.angle is None else self.angle + SMOOTHING * (low - self.angle)
        ratio = (c["up"] - self.angle) / (c["up"] - c["down"])
        self.depth = int(100 * max(0, min(1, ratio)))
        bottom = low <= c["down"]

        # measure what tells the exercises apart
        if push:
            width = math.dist(pts[11], pts[12]) or 1
            gap = math.dist(pts[15], pts[16]) / width
            self.reading = f"hands {gap:.1f}"
            if self.stage == "down" and gap < CLAP_GAP:
                self.clapped = True
            if any(seen(k, e) and math.dist(pts[k], pts[e]) / width < TUCK_GAP
                   for k, e in ((25, 13), (26, 14))):
                self.tucked = True
            if self.stage == "down" and any(
                    seen(h, a, w) and joint_angle(pts[h], pts[a], pts[w]) > REACH_ANGLE
                    for h, a, w in ((23, 11, 15), (24, 12, 16))):
                self.reached = True
            if bottom:
                self.note("hands", gap)
                if seen(27, 28):
                    d = [(pts[27][i] + pts[28][i] - pts[11][i] - pts[12][i]) / 2
                         for i in range(3)]
                    self.note("slope", d[1] / (math.hypot(*d) or 1))
        elif seen(23, 24, 27, 28):
            hx, hz = pts[24][0] - pts[23][0], pts[24][2] - pts[23][2]
            size = math.hypot(hx, hz) or 1
            ax, az = pts[28][0] - pts[27][0], pts[28][2] - pts[27][2]
            side = abs(ax * hx + az * hz) / size ** 2
            step = abs(ax * hz - az * hx) / size ** 2
            self.reading = f"feet side {side:.1f}  step {step:.1f}"
            if bottom:
                self.note("side", side)
                self.note("step", step)
                self.note("back", max(angles))

        if high >= c["up"]:
            if self.stage == "down":
                why = self.wrong()
                if why:
                    self.feedback = "Not counted: " + why
                else:
                    self.count += 1
                    self.feedback = "Good rep!"
                self.clear()
            elif not self.feedback.startswith(("Good", "Not")):
                self.feedback = "Go down"
            self.stage = "up"
        elif bottom and self.stage:
            self.stage, self.feedback = "down", "Push up" if push else "Stand up"
        elif self.stage is None:
            self.feedback = "Straighten fully to start"
        elif self.stage == "up":
            self.feedback = "Lower"


# ======== 30-DAY LOG ========
def load_log():
    try:
        with open(SAVE_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def add_rep(log, section, name):
    day = log.setdefault(datetime.date.today().isoformat(), {})
    reps = day.setdefault(section, {})
    reps[name] = reps.get(name, 0) + 1


def save_log(log):
    with open(SAVE_FILE, "w") as f:
        json.dump(log, f)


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


def say(text):
    """Spoken voice if the computer has one; the text is on screen anyway."""
    for app in ("spd-say", "espeak-ng", "espeak", "say"):
        if shutil.which(app):
            subprocess.Popen([app, text], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return


# ======== SCREEN ========
def draw_skeleton(cv2, img, pts, visibility, scale, push=True):
    """Arms for push-ups, legs for squats."""
    bones = ([(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)] if push else
             [(23, 24), (23, 25), (25, 27), (24, 26), (26, 28)])
    thick = max(2, int(4 * scale))
    for a, b in bones:
        if visibility[a] >= MIN_VISIBILITY and visibility[b] >= MIN_VISIBILITY:
            cv2.line(img, pts[a], pts[b], (255, 255, 255), thick, cv2.LINE_AA)
    for i in {j for bone in bones for j in bone}:
        if visibility[i] >= MIN_VISIBILITY:
            cv2.circle(img, pts[i], max(4, int(7 * scale)), (245, 245, 245),
                       cv2.FILLED, cv2.LINE_AA)


def draw_setup(cv2, img, goal, gap, k):
    h, w = img.shape[:2]
    cx = w // 2
    shade(cv2, img, (0, 0), (w, h), 0.7)
    put(cv2, img, "READY TO TRAIN?", cx, h * .18, 1.2 * k, (245, 245, 245), 2 * k, True)
    put(cv2, img, f"Goal: {goal} push-ups", cx, h * .38, 1.0 * k, bold=2 * k, centre=True)
    put(cv2, img, "+ / -  to change", cx, h * .46, .6 * k, centre=True)
    put(cv2, img, f"Max {gap} sec between reps", cx, h * .60, .8 * k, centre=True)
    put(cv2, img, "] / [  to change", cx, h * .68, .6 * k, centre=True)
    put(cv2, img, "ENTER = start with goal", cx, h * .83, .7 * k, (0, 255, 0), centre=True)
    put(cv2, img, "N = no goal, just count", cx, h * .91, .7 * k, centre=True)


# ======== LOOK: font, glass, animated icons ========
FONTS = ("Inter-Medium", "Inter-Regular", "Ubuntu-M", "NotoSans-Medium",
         "Cantarell-Regular", "NotoSans-Regular", "segoeui", "DejaVuSans")


def find_font():
    found = {}
    for root in ("/usr/share/fonts", os.path.expanduser("~/.fonts"),
                 "C:/Windows/Fonts", "/System/Library/Fonts"):
        for folder, _, files in os.walk(root):
            for f in files:
                found[os.path.splitext(f)[0]] = os.path.join(folder, f)
    return next((found[n] for n in FONTS if n in found), "DejaVuSans.ttf")


FONT_PATH, FONT_CACHE = find_font(), {}


def put(cv2, img, msg, x, y, size, color=(255, 255, 255), bold=2, centre=False):
    px = max(10, int(size * 28))
    if px not in FONT_CACHE:
        try:
            FONT_CACHE[px] = ImageFont.truetype(FONT_PATH, px)
        except OSError:
            FONT_CACHE[px] = ImageFont.load_default()
    font = FONT_CACHE[px]
    left, top, right, bottom = font.getbbox(msg, anchor="ls")
    if centre:
        x -= (right - left) / 2
    x, y = int(x), int(y)
    x1, y1 = max(0, x + left - 3), max(0, y + top - 3)
    x2, y2 = min(img.shape[1], x + right + 4), min(img.shape[0], y + bottom + 4)
    if x2 <= x1 or y2 <= y1:
        return
    patch = Image.fromarray(img[y1:y2, x1:x2].copy())
    d = ImageDraw.Draw(patch)
    d.text((x - x1 + 1, y - y1 + 2), msg, font=font, fill=(0, 0, 0), anchor="ls")
    d.text((x - x1, y - y1), msg, font=font, fill=color, anchor="ls")
    img[y1:y2, x1:x2] = np.array(patch)


def shade(cv2, img, p1, p2, radius=18):
    """Frosted glass panel: blur, light tint, rounded edge, top shine."""
    x1, y1 = max(0, p1[0]), max(0, p1[1])
    x2, y2 = min(img.shape[1], p2[0]), min(img.shape[0], p2[1])
    roi = img[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    r = max(1, min(radius, h // 2, w // 2))
    mask = np.zeros((h, w), np.uint8)
    edge = np.zeros_like(roi)

    def rounded(target, colour, t):
        for cx, cy, start in ((r, r, 180), (w - r - 1, r, 270),
                              (w - r - 1, h - r - 1, 0), (r, h - r - 1, 90)):
            cv2.ellipse(target, (cx, cy), (r, r), start, 0, 90, colour, t, cv2.LINE_AA)
        if t < 0:
            cv2.rectangle(target, (r, 0), (w - r - 1, h - 1), colour, -1)
            cv2.rectangle(target, (0, r), (w - 1, h - r - 1), colour, -1)
        else:
            for a, b in (((r, 0), (w - r, 0)), ((r, h - 1), (w - r, h - 1)),
                         ((0, r), (0, h - r)), ((w - 1, r), (w - 1, h - r))):
                cv2.line(target, a, b, colour, t, cv2.LINE_AA)

    rounded(mask, 255, -1)
    frost = cv2.GaussianBlur(roi, (0, 0), 9).astype(np.float32) * .72 + 255 * .10
    frost += np.linspace(28, 0, h)[:, None, None]
    frost = np.clip(frost, 0, 255).astype(np.uint8)
    roi[mask > 0] = frost[mask > 0]
    rounded(edge, (90, 90, 90), 1)
    cv2.add(roi, edge, dst=roi)


def backdrop(cv2):
    img = np.zeros((640, 960, 3), np.uint8)
    img[:] = np.linspace(48, 12, 640)[:, None, None]
    for x, y, r in ((150, 120, 170), (780, 200, 220), (420, 560, 240)):
        layer = np.zeros_like(img)
        cv2.circle(layer, (x, y), r, (70, 70, 70), -1)
        img = cv2.add(img, cv2.GaussianBlur(layer, (0, 0), 45))
    return img


# Stick figures on a 100 x 60 grid: (top pose, bottom pose).
# Each pose is a list of lines; the first point given alone is the head.
def side(hy, ey, ex=58, hand=(66, 52), feet=(6, 52), hip=None):
    sh = (70, hy)
    hip = hip or (42, (hy + feet[1]) / 2)
    return [[(85, hy - 2)], [sh, hip, feet], [sh, (ex, ey), hand]]


def front(y, gap, elbow=26):
    out = [[(50, y - 13)], [(38, y), (62, y)]]
    for sign in (-1, 1):
        out.append([(50 + sign * 12, y), (50 + sign * elbow, y + (52 - y) * .45),
                    (50 + sign * gap, 52)])
    return out


def legs(y, knee, foot, lean=0):
    out = [[(50 + lean, y - 27)], [(50 + lean, y - 17), (50, y)]]
    for sign in (-1, 1):
        out.append([(50, y), (50 + sign * knee, (y + 56) / 2), (50 + sign * foot, 56)])
    return out


BENCH_HI = [[(62, 42), (92, 42)], [(66, 42), (66, 56)], [(88, 42), (88, 56)]]
BENCH_LO = [[(0, 34), (20, 34)], [(3, 34), (3, 56)], [(17, 34), (17, 56)]]
ICONS = {
    "flat": (side(24, 37), side(40, 26)),
    "diamond": (front(24, 3, 22) + [[(47, 52), (50, 46), (53, 52), (50, 57), (47, 52)]],
                front(36, 3, 32) + [[(47, 52), (50, 46), (53, 52), (50, 57), (47, 52)]]),
    "wide": (front(26, 42, 30), front(40, 42, 38)),
    "close": (front(22, 11, 14), front(38, 11, 16)),
    "clap": (front(20, 2, 22) + [[(50, 40), (50, 34)], [(42, 42), (37, 38)], [(58, 42), (63, 38)]],
             front(38, 20, 32)),
    "spider": (side(24, 37), side(40, 26) + [[(42, 46), (60, 36), (46, 56)]]),
    "incline": (side(10, 24, 62, (68, 41), (8, 54)) + BENCH_HI,
                side(26, 16, 58, (68, 41), (8, 54)) + BENCH_HI),
    "decline": (side(27, 40, 62, (68, 54), (10, 33)) + BENCH_LO,
                side(42, 30, 56, (68, 54), (10, 33)) + BENCH_LO),
    "super": (side(22, 36), side(26, 28, 84, (98, 25), (6, 33), (42, 31))),
    "pike": ([[(70, 33)], [(64, 26), (44, 8), (16, 54)], [(64, 26), (70, 40), (76, 54)]],
             [[(78, 46)], [(68, 40), (44, 14), (16, 54)], [(68, 40), (60, 42), (76, 54)]]),
    "squat": (legs(32, 6, 8), legs(44, 17, 9)),
    "sumo": (legs(32, 14, 24), legs(44, 30, 27)),
    "lunge": ([[(50, 8)], [(50, 17), (50, 33)], [(50, 33), (60, 44), (68, 56)], [(50, 33), (40, 44), (32, 56)]],
              [[(50, 17)], [(50, 26), (50, 42)], [(50, 42), (70, 40), (70, 56)], [(50, 42), (38, 54), (20, 56)]]),
}


def icon(cv2, img, name, x, y, scale, speed=3.0):
    t = (math.sin(time.monotonic() * speed) + 1) / 2
    thick = max(2, int(scale * 4))
    for a, b in zip(*ICONS[name]) if len(ICONS[name][0]) == len(ICONS[name][1]) else zip(
            ICONS[name][int(t > .5)], ICONS[name][int(t > .5)]):
        line = [(int((x + (p[0] + (q[0] - p[0]) * t) * scale) * 16),
                 int((y + (p[1] + (q[1] - p[1]) * t) * scale) * 16)) for p, q in zip(a, b)]
        if len(line) == 1:
            cv2.circle(img, line[0], int(6 * scale * 16), (245, 245, 245), -1, cv2.LINE_AA, 4)
        for p, q in zip(line, line[1:]):
            cv2.line(img, p, q, (245, 245, 245), thick, cv2.LINE_AA, 4)


def button(cv2, img, buttons, action, x, y, w, h, label="", pic=None):
    shade(cv2, img, (x, y), (x + w, y + h))
    if pic:
        scale = min((w - 40) / 100, (h - 50) / 60)
        icon(cv2, img, pic, x + (w - 100 * scale) / 2, y + 8, scale)
    put(cv2, img, label, x + w // 2, y + (h - 14 if pic else h // 2 + 7), .65, centre=True)
    buttons.append((x, y, x + w, y + h, action))


def draw_menu(cv2, screen, section, chosen, log):
    img = backdrop(cv2)
    buttons = []
    title = lambda t: put(cv2, img, t, 480, 55, 1.2, (245, 245, 245), 2, True)
    if screen == "home":
        title("CHOOSE YOUR WORKOUT")
        for i, (key, (name, items)) in enumerate(SECTIONS.items()):
            button(cv2, img, buttons, ("section", key), 220 + i * 280, 180, 240, 170, name, items[0]["icon"])
        button(cv2, img, buttons, ("go", "days"), 340, 420, 280, 80, "MY 30 DAYS")
    elif screen == "list":
        title(SECTIONS[section][0])
        for i, e in enumerate(SECTIONS[section][1]):
            button(cv2, img, buttons, ("exercise", e), 25 + i % 4 * 232, 90 + i // 4 * 160, 215, 140, e["name"], e["icon"])
    elif screen == "level":
        title(chosen["name"].upper())
        icon(cv2, img, chosen["icon"], 380, 70, 2)
        put(cv2, img, chosen["tip"], 480, 222, .7, centre=True)
        for i, level in enumerate(LEVELS):
            sets, reps, rest = plan(chosen, level)
            button(cv2, img, buttons, ("level", level), 230, 240 + i * 82, 500, 68,
                   f"{level}: {sets} x {reps}, rest {rest}s")
        button(cv2, img, buttons, ("level", None), 230, 486, 500, 68, "Free count (no goal)")
    else:
        title("30-DAY CHALLENGE")
        start = datetime.date.fromisoformat(min(log)) if log else datetime.date.today()
        start += datetime.timedelta(days=(datetime.date.today() - start).days // 30 * 30)
        for n in range(30):
            date = start + datetime.timedelta(days=n)
            day = log.get(date.isoformat(), {})
            done = [sum(day.get(k, {}).values()) for k in SECTIONS]
            met = any(d >= DAILY_GOAL[k] for d, k in zip(done, SECTIONS))
            x, y = 90 + n % 6 * 132, 85 + n // 6 * 92
            colour = (200, 200, 200) if met else (110, 110, 110) if any(done) else (50, 50, 50)
            cv2.rectangle(img, (x, y), (x + 120, y + 80), colour, -1)
            if date == datetime.date.today():
                cv2.rectangle(img, (x, y), (x + 120, y + 80), (255, 255, 255), 3)
            put(cv2, img, f"Day {n + 1}", x + 60, y + 30, .6, centre=True)
            put(cv2, img, f"P{done[0]}  L{done[1]}", x + 60, y + 62, .5, centre=True)
        put(cv2, img, f"Bright = daily goal met ({DAILY_GOAL['push']} push or {DAILY_GOAL['legs']} leg reps)",
            480, 570, .6, centre=True)
    if screen != "home":
        button(cv2, img, buttons, ("back", None), 20, 578, 150, 50, "< BACK")
    return img, buttons


def draw_workout(cv2, img, chosen, counter, goal, set_no, message, k):
    h, w = img.shape[:2]
    shade(cv2, img, (0, 0), (w, int(100 * k)))
    shade(cv2, img, (0, h - int(75 * k)), (w, h))
    put(cv2, img, str(counter.count), 20 * k, 75 * k, 2.4 * k, (245, 245, 245), 4 * k)
    put(cv2, img, chosen["name"], 150 * k, 35 * k, .8 * k)
    info = "Free count"
    if goal:
        sets, reps, _ = goal
        info = f"Set {set_no}/{sets}   {counter.count}/{reps} reps"
        cv2.rectangle(img, (int(150 * k), int(75 * k)),
                      (int(150 * k + (w - 170 * k) * min(1, counter.count / reps)), int(90 * k)),
                      (245, 245, 245), -1)
    put(cv2, img, info, 150 * k, 65 * k, .6 * k)
    angle = "--" if counter.angle is None else int(counter.angle)
    put(cv2, img, counter.feedback, w // 2, h - 40 * k, .8 * k, centre=True)
    put(cv2, img, f"angle {angle}   depth {counter.depth}%   {counter.reading}   B = back", w // 2, h - 12 * k, .5 * k, centre=True)
    if message:
        put(cv2, img, message, w // 2, h // 2, 1.5 * k, (245, 245, 245), 3 * k, True)


def run():
    import cv2
    import mediapipe as mp

    sounds = {name: make_wav(name, notes) for name, notes in SOUNDS.items()}
    log = load_log()
    screen, section, chosen = "home", "push", None
    goal = counter = cap = None
    set_no, ready_until, rest_until, cheer_until = 1, 0, 0, 0
    buttons, clicks, smooth = [], [], None

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.extend(a for x1, y1, x2, y2, a in buttons if x1 <= x <= x2 and y1 <= y <= y2)

    def ready():
        say("Ready to go")
        play(sounds["beep"])
        return time.monotonic() + 3

    window = "Workout Trainer"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)
    pose = mp.solutions.pose.Pose(model_complexity=1)

    while True:
        now = time.monotonic()
        if screen != "workout":
            img, buttons = draw_menu(cv2, screen, section, chosen, log)
        else:
            buttons = []
            ok, img = cap.read()
            if not ok:
                img = np.zeros((480, 640, 3), np.uint8)
                counter.feedback = "Camera not available"
            h, w = img.shape[:2]
            k = max(0.5, min(w / 640, h / 480))
            message = ""
            if rest_until:
                message = f"REST {max(0, int(rest_until - now) + 1)}s"
                if now >= rest_until:
                    rest_until, set_no = 0, set_no + 1
                    counter = RepCounter(chosen)
                    ready_until = ready()
            elif now < ready_until:
                message = "Ready to go"
            elif ok:
                res = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if res.pose_landmarks:
                    lms = res.pose_landmarks.landmark
                    vis = [p.visibility for p in lms]
                    pts = [(int(p.x * w), int(p.y * h)) for p in lms]
                    if smooth and math.dist(smooth[0], pts[0]) < w / 4:
                        pts = [(int(o[0] * .4 + n[0] * .6), int(o[1] * .4 + n[1] * .6))
                               for o, n in zip(smooth, pts)]
                    smooth = pts
                    before = counter.count
                    if not (goal and set_no == goal[0] and counter.count >= goal[1]):
                        counter.update([(p.x, p.y, p.z) for p in res.pose_world_landmarks.landmark], pts, vis)
                    draw_skeleton(cv2, img, pts, vis, k, section == "push")
                    if counter.count > before:
                        add_rep(log, section, chosen["name"])
                        save_log(log)
                        finished = goal and counter.count >= goal[1]
                        play(sounds["cheer" if finished else "beep"])
                        if finished:
                            cheer_until = now + 4
                            if set_no < goal[0]:
                                rest_until = now + goal[2]
                else:
                    counter.pause("No person detected")
            if goal and set_no == goal[0] and counter.count >= goal[1]:
                message = "WORKOUT COMPLETE!"
            elif now < cheer_until and rest_until:
                message = f"SET DONE! {message}"
            img = cv2.flip(img, 1)
            draw_workout(cv2, img, chosen, counter, goal, set_no, message, k)

        cv2.imshow(window, img)
        key = cv2.waitKey(15) & 0xFF
        if key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
        if screen == "workout" and key == ord("b"):
            cap.release()
            screen = "level"
        elif screen == "workout" and key == ord("r"):
            counter, set_no, rest_until = RepCounter(chosen), 1, 0
            ready_until = ready()

        if clicks:
            action, value = clicks[0]
            clicks.clear()
            if action == "section":
                section, screen = value, "list"
            elif action == "go":
                screen = value
            elif action == "exercise":
                chosen, screen = value, "level"
            elif action == "back":
                screen = "list" if screen == "level" else "home"
            elif action == "level":
                goal = plan(chosen, value) if value else None
                cap = cv2.VideoCapture(0)
                counter, set_no, rest_until = RepCounter(chosen), 1, 0
                screen, ready_until = "workout", ready()

    if cap:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
