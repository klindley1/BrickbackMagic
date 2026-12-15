from machine import Pin, PWM, UART
import time

# ---------- Pins ----------
PIN_CONV = [9, 8]          # conv1dc, conv2dc
PIN_VIB = [6, 7]           # vib1dc, vib2dc
PIN_SERVOS = [10, 11, 12, 13]  # servo1..4

# ---------- Settings ----------
DC_FREQ = 1000
ConvSpeed = [100, 100]     # base % duty for conv1, conv2
VibSpeed = [100, 100]      # base % duty for vib1, vib2

# The one and only feed speed, as % of base PWM: [conv1, vib1, vib2]
FEED_SPEED = [50, 40, 45]

# conv1 pulsing while feeding: runs CONV1_ON_TIME out of every CONV1_PERIOD seconds
CONV1_ON_TIME = 1      # seconds conv1 runs
CONV1_PERIOD = 4       # seconds per cycle

AngNeutral = 5
AngDown = 25
ConvRunTime = [3, 5, 7, 9]   # seconds per bin 1-4
Bin0RunTime = 12             # command "0": conveyor only, no servo
ServoSetTime = 0.6

running = False        # conv2 on (during a sort cycle)
paused = False         # True after "photo"/"stop" until GO
go = False             # feed motors (conv1, vib1, vib2) only run while True
busy = False           # True while a sort cycle is in progress
feed_start = 0         # time of the last GO, starts the conv1 cycle
conv1_active = False   # whether conv1 is currently on


def make_servo(pin):
    s = PWM(Pin(pin))
    s.freq(50)
    return s


def make_dc(pin):
    p = PWM(Pin(pin))
    p.freq(DC_FREQ)
    p.duty_u16(0)
    return p


def set_angle(servo, angle):
    angle = max(0, min(180, angle))
    us = 500 + (2000) * angle / 180
    servo.duty_u16(int(us / 20000 * 65535))


def set_pct(pwm, pct):
    pct = max(0, min(100, pct))
    pwm.duty_u16(int(pct / 100 * 65535))


servos = [make_servo(p) for p in PIN_SERVOS]
conv = [make_dc(p) for p in PIN_CONV]
vib = [make_dc(p) for p in PIN_VIB]

uart = UART(0, baudrate=115200, tx=Pin(0), rx=Pin(1))


# ---------- Motor control ----------
def conv1_should_run():
    """True during the 'on' part of the conv1 cycle while feeding."""
    if not (go and not paused):
        return False
    t = time.ticks_diff(time.ticks_ms(), feed_start) % int(CONV1_PERIOD * 1000)
    return t < int(CONV1_ON_TIME * 1000)


def apply_outputs():
    """Push the current state to the motors."""
    global conv1_active
    if go and not paused:
        conv1_active = conv1_should_run()
        set_pct(conv[0], ConvSpeed[0] * FEED_SPEED[0] / 100 if conv1_active else 0)
        set_pct(vib[0], VibSpeed[0] * FEED_SPEED[1] / 100)
        set_pct(vib[1], VibSpeed[1] * FEED_SPEED[2] / 100)
    else:
        conv1_active = False
        set_pct(conv[0], 0)
        set_pct(vib[0], 0)
        set_pct(vib[1], 0)
    # conv2 only runs during a sort/run cycle
    set_pct(conv[1], ConvSpeed[1] if running else 0)


def update_conv1():
    """Called often; switches conv1 on/off when the cycle phase changes."""
    if conv1_should_run() != conv1_active:
        apply_outputs()


def motors_on():
    global running
    running = True
    apply_outputs()


def pause_all():
    """Stop conv1 + vibs (on 'photo' / 'stop')."""
    global paused
    paused = True
    print("feed motors stopped")
    apply_outputs()


def start_feed():
    """GO received: start vibs, and conv1 starts its 1s-on / 2s-off cycle."""
    global go, paused, feed_start
    go = True
    paused = False
    feed_start = time.ticks_ms()
    print("GO -> feed running")
    apply_outputs()


def stop_all():
    """Stop every DC motor and wait for the next GO."""
    global go, running
    go = False
    running = False
    apply_outputs()


def finish_cycle():
    """Lego sorted: stop all DC motors, tell the Pi, wait for GO."""
    global busy
    stop_all()
    busy = False
    uart.write(b"DONE\n")
    print("DONE sent, waiting for GO")


# ---------- UART handling ----------
buf = b""
pending_bin = None   # -1 = conveyor only (cmd 0), 0-3 = bins 1-4
jobs = []            # queued bins waiting to run


def poll():
    """Read UART. go/photo/stop act immediately; bin/START commands are queued."""
    global buf, pending_bin
    update_conv1()
    if uart.any():
        buf += uart.read()
    while b"\n" in buf:
        line, buf = buf.split(b"\n", 1)
        line = line.strip().lower()
        if not line:
            continue
        print("got:", line)
        if line == b"go":
            if not busy:              # ignore GO in the middle of a sort cycle
                start_feed()
        elif line == b"photo":
            pause_all()
        elif line == b"stop":
            # stop_all()                # all DC motors off, wait for the next GO
            # pending_bin = None        # drop any half-received bin command
            # jobs.clear()              # drop queued sorts
            pause_all()
            print("STOP -> all DC motors stopped")
        elif line in (b"0", b"1", b"2", b"3", b"4"):
            pending_bin = int(line) - 1      # 0 -> -1
        elif line == b"start" and pending_bin is not None:
            jobs.append(pending_bin)
            pending_bin = None


def wait(seconds):
    """Sleep while still listening for commands."""
    end = time.ticks_add(time.ticks_ms(), int(seconds * 1000))
    while time.ticks_diff(end, time.ticks_ms()) > 0:
        poll()
        time.sleep(0.02)


# ---------- Sequences ----------
def run_conveyor_only():
    global busy
    busy = True
    print("Conveyor only for", Bin0RunTime, "s")
    motors_on()                 # conv2 only (feed is paused/off)
    wait(Bin0RunTime)
    finish_cycle()


def push_to_bin(i):
    global busy
    busy = True
    print("Bin", i + 1, "- servo", i + 1, "at", AngDown, "deg, run", ConvRunTime[i], "s")
    set_angle(servos[i], AngDown)
    wait(ServoSetTime)

    motors_on()
    wait(ConvRunTime[i])
    stop_all()                  # all DC motors off right after conv2 stops

    print("  lifting servo", i + 1)
    set_angle(servos[i], AngNeutral)
    wait(ServoSetTime)

    finish_cycle()              # send DONE, wait for GO


try:
    stop_all()   # everything off until GO
    for s in servos:
        set_angle(s, AngNeutral)
    time.sleep(ServoSetTime)

    print("Waiting for GO from Pi...")
    while True:
        poll()
        if jobs:
            b = jobs.pop(0)
            if b == -1:
                run_conveyor_only()
            else:
                push_to_bin(b)
        time.sleep(0.02)

finally:
    for m in conv + vib:
        m.duty_u16(0)
    for s in servos:
        s.deinit()
    for m in conv + vib:
        m.deinit()
