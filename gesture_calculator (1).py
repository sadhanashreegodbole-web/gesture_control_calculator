"""
Gesture Calculator - Control arithmetic with your hands!

Gesture Control Reference:
  DIGITS:
    1-5 fingers (one hand)         → Numbers 1–5
    5 + 1-4 fingers (both hands)   → Numbers 6–9
    One hand, 0 fingers (fist)     → Number 0

  OPERATORS (both hands):
    1 + 1 fingers                  → Addition      (+)
    1 + 2 fingers                  → Subtraction   (-)
    1 + 3 fingers                  → Multiplication (*)
    1 + 4 fingers                  → Division      (/)
    3 + 3 fingers                  → Decimal point (.)

  COMMANDS (both hands):
    0 + 0 fingers (both fists)     → Evaluate      (=)
    2 + 2 fingers                  → Delete last   (⌫)
    5 + 5 fingers (all fingers)    → Clear input   (C)
    Index finger right < left X    → Exit app

Requirements:
    pip install opencv-python mediapipe numpy
"""

import cv2
import mediapipe as mp
import numpy as np
import time


# ── MediaPipe setup ────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# ── Constants ──────────────────────────────────────────────────────────────────
GESTURE_HOLD_FRAMES = 20          # frames a gesture must be stable before firing
COOLDOWN_FRAMES     = 30          # frames to ignore after an action fires
FONT                = cv2.FONT_HERSHEY_SIMPLEX

# Colours (BGR)
CLR_BG      = (15,  15,  15)
CLR_PANEL   = (30,  30,  30)
CLR_GREEN   = (80, 200,  80)
CLR_CYAN    = (200, 220,  20)
CLR_ORANGE  = (30, 165, 255)
CLR_RED     = (60,  60, 220)
CLR_WHITE   = (240, 240, 240)
CLR_GRAY    = (120, 120, 120)
CLR_YELLOW  = (0,  220, 220)


# ── Finger counting ────────────────────────────────────────────────────────────

TIP_IDS = [4, 8, 12, 16, 20]   # landmark indices for finger tips

def count_fingers(hand_landmarks, handedness_label: str) -> int:
    """Return number of extended fingers for one hand (0-5)."""
    lm = hand_landmarks.landmark
    fingers = []

    # Thumb: compare tip x vs ip x (mirror for left hand)
    if handedness_label == "Right":
        fingers.append(1 if lm[4].x < lm[3].x else 0)
    else:
        fingers.append(1 if lm[4].x > lm[3].x else 0)

    # Other four fingers: tip y above pip y means extended
    for tip in TIP_IDS[1:]:
        fingers.append(1 if lm[tip].y < lm[tip - 2].y else 0)

    return sum(fingers)


def get_index_tip_x(hand_landmarks) -> float:
    """Return normalised x of index-finger tip."""
    return hand_landmarks.landmark[8].x


# ── Gesture decoder ────────────────────────────────────────────────────────────

def decode_gesture(hands_data: list) -> tuple[str, str]:
    """
    hands_data: list of (count, handedness_label, landmarks)
    Returns (symbol, description)
    """
    n = len(hands_data)

    if n == 0:
        return ("", "No hands")

    if n == 1:
        count, label, _ = hands_data[0]
        if count == 0:
            return ("0", "Digit 0")
        if 1 <= count <= 5:
            return (str(count), f"Digit {count}")
        return ("", "Unknown")

    # Two hands ────────────────────────────────────────────────────────────────
    # Sort so we have consistent (left, right) regardless of detection order
    # MediaPipe labels are from camera's POV (mirrored), so "Right" appears on left side of frame
    left_data  = next((d for d in hands_data if d[1] == "Left"),  None)
    right_data = next((d for d in hands_data if d[1] == "Right"), None)

    if left_data is None or right_data is None:
        # Both same handedness edge-case – use raw order
        a_count, _, _ = hands_data[0]
        b_count, _, _ = hands_data[1]
    else:
        a_count, _, _ = left_data
        b_count, _, _ = right_data

    pair = (a_count, b_count)

    # Exit: index finger of one hand to the left of the other hand's index finger
    # (right hand index x < left hand index x in normalised coords)
    if left_data and right_data:
        left_idx_x  = get_index_tip_x(left_data[2])
        right_idx_x = get_index_tip_x(right_data[2])
        # In mirrored display right hand is on left side → right_idx_x < left_idx_x
        if right_idx_x < left_idx_x and a_count == 1 and b_count == 1:
            return ("EXIT", "Exit application")

    # Commands (order-independent)
    sorted_pair = tuple(sorted(pair))

    if sorted_pair == (0, 0):  return ("=",    "Evaluate")
    if sorted_pair == (2, 2):  return ("DEL",  "Delete last")
    if sorted_pair == (5, 5):  return ("CLR",  "Clear all")

    # Decimal point: both hands show 3 fingers
    if sorted_pair == (3, 3):
        return (".", "Decimal point")

    # Operators: one hand shows 1 finger
    if 1 in pair:
        other = b_count if a_count == 1 else a_count
        if other == 1: return ("+", "Addition")
        if other == 2: return ("-", "Subtraction")
        if other == 3: return ("*", "Multiplication")
        if other == 4: return ("/", "Division")

    # Digits 6-9: one hand shows 5 fingers
    if 5 in pair:
        other = b_count if a_count == 5 else a_count
        if 1 <= other <= 4:
            return (str(5 + other), f"Digit {5 + other}")

    return ("", f"Unknown ({a_count},{b_count})")


# ── Calculator logic ───────────────────────────────────────────────────────────

def safe_eval(expression: str) -> str:
    """Safely evaluate a simple arithmetic expression."""
    try:
        # Allow only digits and operators
        sanitised = expression.replace(" ", "")
        allowed = set("0123456789+-*/.()")
        if not all(c in allowed for c in sanitised):
            return "Error"
        result = eval(sanitised)  # noqa: S307 – safe after sanitisation
        # Format nicely
        if isinstance(result, float) and result.is_integer():
            return str(int(result))
        return f"{result:.6g}"
    except ZeroDivisionError:
        return "Div/0!"
    except Exception:
        return "Error"


# ── Drawing helpers ────────────────────────────────────────────────────────────

def draw_rounded_rect(img, x1, y1, x2, y2, radius, color, thickness=-1):
    if thickness == -1:
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        for cx, cy in [(x1+radius, y1+radius), (x2-radius, y1+radius),
                       (x1+radius, y2-radius), (x2-radius, y2-radius)]:
            cv2.circle(img, (cx, cy), radius, color, -1)
    else:
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
        for cx, cy in [(x1+radius, y1+radius), (x2-radius, y1+radius),
                       (x1+radius, y2-radius), (x2-radius, y2-radius)]:
            cv2.circle(img, (cx, cy), radius, color, thickness)


def draw_ui(frame, expression, result, gesture_sym, gesture_desc,
            hold_progress, cooldown_active, fps):
    h, w = frame.shape[:2]
    panel_w = 340
    panel = np.full((h, panel_w, 3), CLR_PANEL, dtype=np.uint8)

    # Title
    cv2.putText(panel, "GESTURE", (20, 40), FONT, 0.9, CLR_CYAN, 2)
    cv2.putText(panel, "CALCULATOR", (20, 70), FONT, 0.9, CLR_CYAN, 2)
    cv2.line(panel, (20, 80), (panel_w - 20, 80), CLR_GRAY, 1)

    # Expression box
    draw_rounded_rect(panel, 15, 95, panel_w - 15, 155, 8, (45, 45, 45))
    expr_display = expression[-22:] if len(expression) > 22 else expression
    cv2.putText(panel, expr_display or "_", (25, 140), FONT, 0.75, CLR_WHITE, 2)

    # Result box
    draw_rounded_rect(panel, 15, 165, panel_w - 15, 225, 8, (20, 50, 20))
    res_color = CLR_GREEN if result and result not in ("Error", "Div/0!") else CLR_RED
    cv2.putText(panel, f"= {result}" if result else "= ...", (25, 208), FONT, 0.85, res_color, 2)

    cv2.line(panel, (20, 235), (panel_w - 20, 235), CLR_GRAY, 1)

    # Current gesture
    cv2.putText(panel, "GESTURE DETECTED", (20, 265), FONT, 0.45, CLR_GRAY, 1)
    sym_color = CLR_YELLOW if gesture_sym else CLR_GRAY
    cv2.putText(panel, gesture_sym or "---", (20, 300), FONT, 1.2, sym_color, 2)
    cv2.putText(panel, gesture_desc, (20, 325), FONT, 0.45, CLR_GRAY, 1)

    # Hold progress bar
    bar_x1, bar_y = 20, 345
    bar_w = panel_w - 40
    draw_rounded_rect(panel, bar_x1, bar_y, bar_x1 + bar_w, bar_y + 14, 5, (50, 50, 50))
    fill = int(bar_w * hold_progress)
    if fill > 0:
        bar_color = CLR_ORANGE if not cooldown_active else CLR_GRAY
        draw_rounded_rect(panel, bar_x1, bar_y, bar_x1 + fill, bar_y + 14, 5, bar_color)
    cv2.putText(panel, "HOLD" if not cooldown_active else "COOLDOWN",
                (bar_x1, bar_y + 28), FONT, 0.38, CLR_GRAY, 1)

    cv2.line(panel, (20, 375), (panel_w - 20, 375), CLR_GRAY, 1)

    # Quick reference
    ref = [
        ("DIGITS", ""),
        ("0 fingers (fist)", "→ 0"),
        ("1-5 fingers",      "→ 1-5"),
        ("5+1..4 fingers",   "→ 6-9"),
        ("OPERATORS", ""),
        ("1+1",  "→ +"),
        ("1+2",  "→ -"),
        ("1+3",  "→ *"),
        ("1+4",  "→ /"),
        ("3+3",  "→ ."),
        ("COMMANDS", ""),
        ("0+0",  "→ Evaluate"),
        ("2+2",  "→ Delete"),
        ("5+5",  "→ Clear"),
        ("Index R<L", "→ Exit"),
    ]
    y = 395
    for label, val in ref:
        if val == "":
            cv2.putText(panel, label, (20, y), FONT, 0.40, CLR_CYAN, 1)
        else:
            cv2.putText(panel, label, (20, y), FONT, 0.36, CLR_GRAY, 1)
            cv2.putText(panel, val, (200, y), FONT, 0.36, CLR_WHITE, 1)
        y += 18

    # FPS
    cv2.putText(panel, f"FPS: {fps:.0f}", (20, h - 15), FONT, 0.4, CLR_GRAY, 1)

    # Combine
    combined = np.hstack([frame, panel])
    return combined


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    expression    = ""
    result        = ""
    last_symbol   = ""
    hold_counter  = 0
    cooldown      = 0
    prev_time     = time.time()

    with mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)          # mirror so it feels natural
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res   = hands.process(rgb)

            # FPS
            now      = time.time()
            fps      = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            # Collect hand data
            hands_data = []
            if res.multi_hand_landmarks and res.multi_handedness:
                for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    label = hd.classification[0].label   # "Left" or "Right"
                    count = count_fingers(lm, label)
                    hands_data.append((count, label, lm))

                    # Draw skeleton
                    mp_draw.draw_landmarks(
                        frame, lm, mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )

                    # Finger count badge
                    tip = lm.landmark[0]
                    bx  = int(tip.x * frame.shape[1])
                    by  = int(tip.y * frame.shape[0]) - 20
                    cv2.putText(frame, str(count), (bx, by), FONT, 1.0, CLR_YELLOW, 2)

            gesture_sym, gesture_desc = decode_gesture(hands_data)

            # EXIT
            if gesture_sym == "EXIT":
                break

            # Gesture hold / cooldown logic
            if cooldown > 0:
                cooldown -= 1
                hold_counter = 0
            else:
                if gesture_sym and gesture_sym == last_symbol:
                    hold_counter += 1
                else:
                    hold_counter = 0
                    last_symbol  = gesture_sym

                if hold_counter >= GESTURE_HOLD_FRAMES and gesture_sym:
                    # ── Fire action ──────────────────────────────────────────
                    if gesture_sym.isdigit():
                        expression += gesture_sym
                        result = ""
                    elif gesture_sym == ".":
                        if expression and expression[-1] not in "+-*/.":
                            expression += gesture_sym
                            result = ""
                    elif gesture_sym in ("+", "-", "*", "/"):
                        if expression and expression[-1] not in "+-*/":
                            expression += gesture_sym
                            result = ""
                    elif gesture_sym == "=":
                        if expression:
                            result = safe_eval(expression)
                            if result not in ("Error", "Div/0!"):
                                expression = result   # chain calculations
                            else:
                                expression = ""
                    elif gesture_sym == "DEL":
                        expression = expression[:-1]
                        result = ""
                    elif gesture_sym == "CLR":
                        expression = ""
                        result = ""

                    hold_counter = 0
                    cooldown     = COOLDOWN_FRAMES

            hold_progress = min(hold_counter / GESTURE_HOLD_FRAMES, 1.0)

            # Draw UI
            output = draw_ui(
                frame, expression, result,
                gesture_sym, gesture_desc,
                hold_progress, cooldown > 0, fps,
            )

            cv2.imshow("Gesture Calculator", output)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Gesture Calculator closed.")


if __name__ == "__main__":
    main()
