"""Print the press, hold and release events of buttons wired to a Raspberry Pi's GPIO header.

Each button is wired between a GPIO pin and GND, so pressed = LOW (the same wiring as gait_speed.py). Run it on the
device and press the buttons; Ctrl+C quits:

    python3 button_events.py
"""
import time
from datetime import datetime

import RPi.GPIO as GPIO  # Raspberry Pi: GPIO numbers (BCM)

# pin -> button name; edit to match the wiring
BUTTONS = {17: "START", 27: "STOP"}
POLL_S = 0.005      # read the pins every 5 ms instead of interrupts (callbacks miss short presses on a Pi 2)
DEBOUNCE_READS = 3  # consecutive reads at the new level before a press or release counts (noise from long wires)
HOLD_S = 1.0        # pressed this long = hold, reported again every HOLD_S while still held


class Button:
    """Debounced state of one button, turned into press, hold and release events."""

    def __init__(self, name):
        self.name = name
        self.pressed = False   # debounced state
        self.changes = 0       # consecutive reads that differ from it
        self.changed_at = 0.0  # time of the first of those reads: when the press or release really happened
        self.pressed_at = 0.0
        self.next_hold = 0.0   # when to report the hold next

    def update(self, low, now):
        """Takes one read of the pin (LOW = pressed) and returns the event it completes as (event, seconds pressed),
        or None."""
        if low != self.pressed:
            if self.changes == 0:
                self.changed_at = now
            self.changes += 1
            if self.changes == DEBOUNCE_READS:
                self.pressed, self.changes = low, 0
                if low:
                    self.pressed_at, self.next_hold = self.changed_at, self.changed_at + HOLD_S
                    return "press", 0.0
                return "release", self.changed_at - self.pressed_at
        else:
            self.changes = 0
            if low and now >= self.next_hold:
                self.next_hold += HOLD_S
                return "hold", now - self.pressed_at
        return None


def main():
    GPIO.setmode(GPIO.BCM)
    for pin in BUTTONS:
        GPIO.setup(pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    buttons = {pin: Button(name) for pin, name in BUTTONS.items()}
    print("Watching " + ", ".join(f"{name} (pin {pin})" for pin, name in BUTTONS.items()) + ". Ctrl+C quits.")
    for pin, button in buttons.items():
        if GPIO.input(pin) == GPIO.LOW:
            print(f"{button.name} reads pressed already: check its wiring")
    try:
        while True:
            now = time.monotonic()
            for pin, button in buttons.items():
                event = button.update(GPIO.input(pin) == GPIO.LOW, now)
                if event:
                    name, seconds = event
                    after = f"  after {seconds:.2f} s" if name != "press" else ""
                    print(f"{datetime.now():%H:%M:%S.%f}"[:-3] + f"  {button.name:<5} (pin {pin}) {name:<7}{after}".rstrip(), flush=True)
            time.sleep(POLL_S)
    except KeyboardInterrupt:
        pass
    finally:
        GPIO.cleanup()


if __name__ == "__main__":
    main()
