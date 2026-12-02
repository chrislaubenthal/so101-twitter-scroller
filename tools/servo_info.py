"""Read-only diagnostics for Feetech/Waveshare STS/ST bus servos.

Scans the bus for servos and prints model number, firmware, voltage limits,
the voltage the servo currently measures, and any error flags. Never writes
anything to the servo.

Usage:
    python tools/servo_info.py /dev/tty.usbmodemXXXXXXXX
"""

import sys

import scservo_sdk as scs

BAUDRATES = [1_000_000, 500_000, 250_000, 115_200]
SCAN_IDS = range(0, 21)

ADDR_FIRMWARE_MAJOR = 0
ADDR_FIRMWARE_MINOR = 1
ADDR_MAX_VOLTAGE = 14
ADDR_MIN_VOLTAGE = 15
ADDR_PRESENT_VOLTAGE = 62
ADDR_PRESENT_TEMPERATURE = 63

ERROR_BITS = {
    scs.ERRBIT_VOLTAGE: "VOLTAGE (voltage outside its limits!)",
    scs.ERRBIT_ANGLE: "ANGLE",
    scs.ERRBIT_OVERHEAT: "OVERHEAT",
    scs.ERRBIT_OVERELE: "OVERCURRENT",
    scs.ERRBIT_OVERLOAD: "OVERLOAD",
}


def read1(ph, port, servo_id, addr):
    value, result, _ = ph.read1ByteTxRx(port, servo_id, addr)
    return value if result == scs.COMM_SUCCESS else None


def volts(raw):
    return "?" if raw is None else f"{raw / 10:.1f} V"


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)

    port = scs.PortHandler(sys.argv[1])
    ph = scs.PacketHandler(0)
    if not port.openPort():
        sys.exit(f"Port {sys.argv[1]} could not be opened (in use, or not plugged in?).")

    found = 0
    try:
        for baudrate in BAUDRATES:
            port.setBaudRate(baudrate)
            for servo_id in SCAN_IDS:
                model, result, error = ph.ping(port, servo_id)
                if result != scs.COMM_SUCCESS:
                    continue
                found += 1
                errors = [name for bit, name in ERROR_BITS.items() if error & bit]
                print(f"Servo found: ID={servo_id} @ {baudrate} baud")
                print(f"  Model number   : {model}  (lerobot expects 777 for sts3215)")
                print(
                    f"  Firmware       : {read1(ph, port, servo_id, ADDR_FIRMWARE_MAJOR)}"
                    f".{read1(ph, port, servo_id, ADDR_FIRMWARE_MINOR)}"
                )
                print(f"  Voltage now    : {volts(read1(ph, port, servo_id, ADDR_PRESENT_VOLTAGE))}")
                print(
                    f"  Allowed        : {volts(read1(ph, port, servo_id, ADDR_MIN_VOLTAGE))}"
                    f" .. {volts(read1(ph, port, servo_id, ADDR_MAX_VOLTAGE))}"
                )
                print(f"  Temperature    : {read1(ph, port, servo_id, ADDR_PRESENT_TEMPERATURE)} C")
                print(f"  Error flags    : {', '.join(errors) if errors else 'none'}")
        if not found:
            print("No servo found. Power supply on? Cable properly seated?")
    finally:
        port.closePort()


if __name__ == "__main__":
    main()
