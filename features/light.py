"""전등 켜기 (담당: 지학). USB 스탠드의 5V 선을 USB 릴레이(LCUS-1 같은 CH340 보드)로 끊고 이음.

사용: from features.light import light_on, light_off
.env 에 LIGHT_PORT=COM5 (장치관리자 > 포트에서 확인). 비어 있으면 화면에 글자만 찍음 (부품 오기 전 개발/시연용).
"""
import os

import serial
from dotenv import load_dotenv

load_dotenv()

# ponytail: LCUS-1 프로토콜 고정(9600bps). 다른 릴레이 보드면 아래 두 줄만 바꾸기.
ON_BYTES = bytes([0xA0, 0x01, 0x01, 0xA2])
OFF_BYTES = bytes([0xA0, 0x01, 0x00, 0xA1])


def _send(data, label):
    port = os.getenv("LIGHT_PORT")
    if not port:
        print(f"[light] (릴레이 없음, 흉내만) {label}")
        return
    with serial.Serial(port, 9600, timeout=1) as s:  # 열고 닫아도 릴레이 상태는 유지됨
        s.write(data)


def light_on():
    _send(ON_BYTES, "ON")


def light_off():
    _send(OFF_BYTES, "OFF")


if __name__ == "__main__":
    import time

    light_on()
    time.sleep(2)
    light_off()
