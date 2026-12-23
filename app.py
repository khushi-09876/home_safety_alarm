

"""Live webcam object detection with your trained YOLO model, with a laptop speaker siren.

Run:   python app.py
Keys:  q or Esc = quit | s = save a screenshot | + / - = change confidence | m = mute/unmute alarm
"""

import argparse  # Read options typed in the terminal
import platform  # Detect Windows, macOS or Linux
import shutil  # Check whether a sound player is installed
import struct  # Pack audio samples into the WAV file
import subprocess  # Play sounds on macOS and Linux
import sys  # Exit the program
import threading  # Play the alarm in the background so the video keeps running
import time  # Used to calculate FPS, alarm timing and file names
import wave  # Write the alarm sound to a WAV file
from pathlib import Path  # Safe file and folder paths

# ======================= SETTINGS (edit here) =======================
MODEL_NAME = "best (5).pt"  # Your model file. Put it in the same folder as app.py, or write a full path
CAMERA_INDEX = 0  # 0 = default webcam, 1 = second camera
CONFIDENCE = 0.60  # Minimum confidence to show a detection (0.0 to 1.0)
IMAGE_SIZE = 640  # Image size used for prediction (use the size you trained with)

# A detected class triggers the alarm if its name CONTAINS one of these words (not case-sensitive).
# The app prints your model's class names at startup, so change this list if they are named differently.
ALERT_KEYWORDS = ("gun", "pistol", "knife", "weapon", "mask", "covered_face")

ALARM_ON = True  # Alarm sound on at start (press m to turn it on or off)
ALARM_SECONDS = 8  # Length of each alarm sound
ALERT_COOLDOWN = 10  # Seconds to wait before the alarm can sound again (keep it longer than ALARM_SECONDS)
ALARM_LOW_HZ = 900  # Lowest pitch of the siren
ALARM_HIGH_HZ = 3000  # Highest pitch of the siren
ALARM_SWEEPS_PER_SECOND = 3  # How fast the siren rises and falls (higher = more annoying)
ALARM_VOLUME = 0.7  # Loudness from 0.0 to 1.0
# ====================================================================

APP_DIR = Path(__file__).resolve().parent  # Folder that contains this script
ALARM_FILE = APP_DIR / "alarm.wav"  # The generated siren sound
WINDOW = "YOLO Webcam (q = quit, s = screenshot, +/- = confidence, m = mute)"  # Window title
SYSTEM = platform.system()  # "Windows", "Darwin" (macOS) or "Linux"

_alarm_lock = threading.Lock()  # Makes sure only one alarm plays at a time


def is_alert(name):
    """Return True if this class name should trigger the alarm."""
    lowered = name.lower()
    return any(word in lowered for word in ALERT_KEYWORDS)


def make_alarm_file(path):
    """Create a harsh, long siren sound as a WAV file. Runs once at startup."""
    rate = 44100  # Samples per second (CD quality)
    total = int(rate * ALARM_SECONDS)  # Total number of samples
    phase = 0.0  # Position inside the current wave cycle
    frames = bytearray()  # Audio data collected here
    for i in range(total):
        t = i / rate  # Time in seconds
        pos = (t * ALARM_SWEEPS_PER_SECOND) % 1.0  # Position inside the current siren sweep (0 to 1)
        tri = 1.0 - abs(2.0 * pos - 1.0)  # Goes 0 -> 1 -> 0 on each sweep
        freq = ALARM_LOW_HZ + (ALARM_HIGH_HZ - ALARM_LOW_HZ) * tri  # Current pitch
        phase += freq / rate  # Move the wave forward
        square = 1.0 if (phase % 1.0) < 0.5 else -1.0  # Square wave sounds harsher than a smooth tone
        frames += struct.pack("<h", int(square * ALARM_VOLUME * 32767))  # Add one 16-bit sample
    with wave.open(str(path), "wb") as w:  # Save as a WAV file
        w.setnchannels(1)  # Mono
        w.setsampwidth(2)  # 16-bit audio
        w.setframerate(rate)
        w.writeframes(bytes(frames))


def play_file(path):
    """Play a sound file through the laptop speaker. Blocks until it finishes."""
    if SYSTEM == "Windows":
        import winsound  # Built into Windows, nothing to install
        winsound.PlaySound(str(path), winsound.SND_FILENAME)
    elif SYSTEM == "Darwin":
        subprocess.run(["afplay", str(path)], check=False)  # Built into macOS
    elif shutil.which("paplay"):
        subprocess.run(["paplay", str(path)], check=False)  # Linux with PulseAudio or PipeWire
    elif shutil.which("aplay"):
        subprocess.run(["aplay", "-q", str(path)], check=False)  # Linux with ALSA
    else:
        print("\a", end="", flush=True)  # Fallback: terminal bell (no audio player found)
        time.sleep(1)


def play_alarm():
    """Play the siren. Runs in a background thread so the video does not freeze."""
    if not _alarm_lock.acquire(blocking=False):  # Skip if the siren is already playing
        return
    try:
        play_file(ALARM_FILE)
    finally:
        _alarm_lock.release()  # Allow the next alarm


def parse_args():
    """Read optional settings from the terminal so the code does not need editing."""
    p = argparse.ArgumentParser(description="Live webcam detection with a YOLO model")  # Create the parser
    p.add_argument("--model", default=MODEL_NAME, help="Model file name or full path (default: %(default)s)")  # Model option
    p.add_argument("--camera", type=int, default=CAMERA_INDEX, help="Camera index (default: %(default)s)")  # Camera option
    p.add_argument("--conf", type=float, default=CONFIDENCE, help="Confidence threshold (default: %(default)s)")  # Confidence option
    p.add_argument("--imgsz", type=int, default=IMAGE_SIZE, help="Prediction image size (default: %(default)s)")  # Size option
    return p.parse_args()  # Return the chosen values


def find_model(name):
    """Return the model path, or None if the file cannot be found."""
    path = Path(name).expanduser()  # Allow ~ in paths
    if path.is_file():  # Full path or path relative to the current folder
        return path
    path = APP_DIR / name  # Look next to app.py
    if path.is_file():
        return path
    return None  # Not found


def main():
    args = parse_args()  # Get settings

    try:  # Import the packages and show a clear message if they are missing
        import cv2  # Webcam and window handling
        from ultralytics import YOLO  # YOLO model loader
    except ImportError:
        print("[ERROR] Required packages are missing.")
        print("        Run this command, then start the app again:")
        print("        pip install -r requirements.txt")
        return 1

    model_path = find_model(args.model)  # Locate the model file
    if model_path is None:  # Stop if the model is missing
        print(f"[ERROR] Model file not found: {args.model}")
        print(f"        1) Copy your trained model into this folder: {APP_DIR}")
        print("        2) Set MODEL_NAME at the top of app.py to the file name")
        print("        3) Or run: python app.py --model path/to/your_model.pt")
        return 1

    print(f"[INFO] Loading model: {model_path}")  # Tell the user which model is used
    try:
        model = YOLO(str(model_path))  # Load the trained model
    except Exception as e:  # Broken or wrong file
        print(f"[ERROR] Could not load the model: {e}")
        print("        Make sure the file is a YOLO .pt model trained with Ultralytics.")
        return 1

    class_names = list(model.names.values())  # All classes the model can detect
    print(f"[INFO] Classes: {class_names}")  # Show what the model can detect
    alert_names = [n for n in class_names if is_alert(n)]  # Classes that will trigger the alarm
    if alert_names:
        print(f"[INFO] Alarm will sound for: {alert_names}")
    else:
        print("[WARNING] No class matches ALERT_KEYWORDS. Edit ALERT_KEYWORDS at the top of app.py.")

    print(f"[INFO] Creating a {ALARM_SECONDS} second alarm sound...")  # Build the siren file
    make_alarm_file(ALARM_FILE)

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY  # Faster camera start on Windows
    cap = cv2.VideoCapture(args.camera, backend)  # Open the webcam
    if not cap.isOpened():  # Camera could not be opened
        print(f"[ERROR] Could not open camera {args.camera}.")
        print("        - Close other apps that use the camera (Zoom, Teams, browser)")
        print("        - Try another index: python app.py --camera 1")
        print("        - Check the camera privacy permission in your system settings")
        return 1

    conf = args.conf  # Current confidence threshold (can change with + and -)
    alarm_on = ALARM_ON  # Current alarm state (can change with m)
    last_alarm = 0.0  # Time the alarm last sounded
    shots = APP_DIR / "captures"  # Folder for screenshots
    prev = time.time()  # Time of the previous frame
    fps = 0.0  # Smoothed frames per second
    print("[INFO] Webcam started. Press q or Esc to quit, m to mute the alarm.")  # Ready message

    try:
        while True:
            ok, frame = cap.read()  # Read one frame from the webcam
            if not ok:  # Camera stopped sending frames
                print("[ERROR] Could not read a frame from the camera.")
                break

            result = model.predict(frame, conf=conf, imgsz=args.imgsz, verbose=False)[0]  # Run detection
            annotated = result.plot()  # Draw boxes and labels on the frame

            counts = {}  # Number of objects per class in this frame
            for c in result.boxes.cls.tolist():  # Loop over detected class IDs
                name = result.names[int(c)]  # Class name
                counts[name] = counts.get(name, 0) + 1  # Count it

            # Alarm check: a weapon or a covered/masked face in this frame
            alerts = [name for name in counts if is_alert(name)]  # Threat classes found in this frame
            if alerts and alarm_on and time.time() - last_alarm >= ALERT_COOLDOWN:
                threading.Thread(target=play_alarm, daemon=True).start()  # Sound the siren in the background
                last_alarm = time.time()  # Start the cooldown
                print(f"[ALERT] Detected: {', '.join(alerts)}")

            now = time.time()  # Current time
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))  # Smooth the FPS value
            prev = now  # Remember this frame time

            alarm_text = "ON" if alarm_on else "OFF"  # Alarm state for the status line
            info = f"FPS: {fps:.1f} | Conf: {conf:.2f} | Objects: {sum(counts.values())} | Alarm: {alarm_text}"
            cv2.putText(annotated, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)  # Draw the status line
            if counts:  # Show a per-class summary when something is detected
                summary = ", ".join(f"{k}: {v}" for k, v in counts.items())  # Example: helmet: 2, person: 3
                cv2.putText(annotated, summary, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)  # Draw the summary
            if alerts:  # Red warning line when a threat is on screen
                cv2.putText(annotated, "ALERT: " + ", ".join(alerts), (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

            cv2.imshow(WINDOW, annotated)  # Show the frame in a window
            key = cv2.waitKey(1) & 0xFF  # Check the keyboard

            if key in (ord("q"), 27):  # q or Esc quits
                break
            if key == ord("s"):  # Save a screenshot
                shots.mkdir(exist_ok=True)  # Create the folder if needed
                out = shots / f"capture_{time.strftime('%Y%m%d_%H%M%S')}.jpg"  # File name with date and time
                cv2.imwrite(str(out), annotated)  # Save the annotated frame
                print(f"[INFO] Saved: {out}")
            if key in (ord("+"), ord("=")):  # Raise confidence
                conf = min(0.95, round(conf + 0.05, 2))
                print(f"[INFO] Confidence: {conf:.2f}")
            if key in (ord("-"), ord("_")):  # Lower confidence
                conf = max(0.05, round(conf - 0.05, 2))
                print(f"[INFO] Confidence: {conf:.2f}")
            if key == ord("m"):  # Mute or unmute the alarm
                alarm_on = not alarm_on
                print(f"[INFO] Alarm {'ON' if alarm_on else 'OFF'}")
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:  # Window closed with the X button
                break
    except KeyboardInterrupt:  # Ctrl+C in the terminal
        print("[INFO] Stopped by user.")
    finally:
        cap.release()  # Free the camera
        cv2.destroyAllWindows()  # Close the window

    print("[INFO] Done.")  # Finished
    return 0


if __name__ == "__main__":
    sys.exit(main())  # Run the app and return its exit code