"""전등 켜기 (담당: 지학). USB 스탠드의 5V 선을 USB 릴레이(LCUS-1 같은 CH340 보드)로 끊고 이음.

사용: from features.light import handle_light_command  (말 → 전등 켜기/끄기, 대화에 붙이는 용도)
     from features.light import light_on, light_off     (직접 켜고 끄기)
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


# ponytail: 낱말 맞추기(API 호출 없음 → 즉시, Gemini 503 걱정 없음). 말을 돌려서 하면 못 알아들음.
# 더 똑똑하게 하려면 parse_light_command 안을 ask_llm("on/off/none 중 하나만")으로 바꾸면 됨.
LIGHT_WORDS = ("불", "전등", "조명", "스탠드", "램프", "라이트")
ON_VERBS = ("켜", "켤")
OFF_VERBS = ("꺼", "끄", "끌")
ON_PHRASES = ("어두워", "깜깜해")  # "어두운 방에서 공부하면?" 같은 질문에 켜지지 않게 활용형만
OFF_PHRASES = ("눈부셔", "눈부시")


def parse_light_command(text):
    """사용자가 한 말 → "on" / "off" / None(전등과 상관없는 말)."""
    has_light = any(w in text for w in LIGHT_WORDS)
    if (has_light and any(v in text for v in OFF_VERBS)) or any(p in text for p in OFF_PHRASES):
        return "off"
    if (has_light and any(v in text for v in ON_VERBS)) or any(p in text for p in ON_PHRASES):
        return "on"
    return None


def handle_light_command(text):
    """말에 전등 요청이 있으면 실행하고 로봇이 할 대답(글자)을 돌려줌. 전등과 상관없으면 None.

    사용: reply = handle_light_command(heard); if reply: speak(reply)
    """
    action = parse_light_command(text)
    if action is None:
        return None
    try:
        light_on() if action == "on" else light_off()
    except serial.SerialException:  # 포트가 틀렸거나 릴레이가 안 꽂힘. 대화는 계속 돼야 함
        return "전등이 연결되어 있지 않아요."
    return "전등을 켰어요." if action == "on" else "전등을 껐어요."


def demo():
    cases = {"불 켜줘": "on", "전등 좀 꺼줘": "off", "스탠드 켜 줄래?": "on", "조명 꺼": "off",
             "너무 어두워": "on", "눈부셔": "off", "오늘 날씨 어때?": None, "컴퓨터 꺼줘": None,
             "불가능한 이유 알려줘": None, "어두운 방에서 공부하면 눈 나빠?": None}
    for text, want in cases.items():
        assert parse_light_command(text) == want, (text, parse_light_command(text), want)
    print("말 해석 점검 OK")
    print(handle_light_command("불 켜줘"), handle_light_command("불 꺼줘"), handle_light_command("안녕"))


if __name__ == "__main__":
    demo()
