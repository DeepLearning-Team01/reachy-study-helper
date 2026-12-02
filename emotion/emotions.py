"""감정 표현 (담당: 지학). 사용: from emotion import express; express("happy")

키프레임 = (head_roll, head_pitch, head_yaw, 왼쪽안테나, 오른쪽안테나, 몸통yaw, 걸리는시간초)
각도는 모두 degree. 동작이 이상하면 이 표의 숫자만 고치면 됨.
"""
import time

import numpy as np
from reachy_mini.utils import create_head_pose

from robot import get_robot

NEUTRAL = (0, 0, 0, 0, 0, 0, 0.6)

# ponytail: 키프레임 표 하나로 전부 처리. 새 감정 = 한 줄 추가.
EMOTIONS = {
    "neutral": [NEUTRAL],
    "happy": [(0, -8, 0, 50, -50, 0, 0.3), (0, -8, 0, -10, 10, 0, 0.3),
              (0, -8, 0, 50, -50, 0, 0.3), (0, -8, 0, -10, 10, 0, 0.3), NEUTRAL],
    # 고개를 숙이면서 안테나가 같이 천천히 축 처지고, 한 번 더 늘어짐
    "sad": [(0, 20, 0, -55, 55, 0, 1.5), (0, 22, 0, -65, 65, 0, 0.6),
            (0, 22, 0, -65, 65, 0, 1.0), NEUTRAL],
    # 고개 숙이고 있다가 → 고개를 확 들면서 안테나도 번쩍
    "surprised": [(0, 15, 0, -20, 20, 0, 0.6), (0, 15, 0, -20, 20, 0, 0.4),
                  (0, -12, 0, 70, -70, 0, 0.25), (0, -12, 0, 70, -70, 0, 0.8), NEUTRAL],
    "curious": [(18, -5, 0, 30, 0, 0, 0.5), (18, -5, 0, 30, 0, 0, 0.8), NEUTRAL],  # 고개 갸우뚱
    "thinking": [(8, -10, 15, 20, 20, 0, 0.6), (8, -10, 15, 20, 20, 0, 1.0), NEUTRAL],
    "agree": [(0, 12, 0, 0, 0, 0, 0.25), (0, -8, 0, 0, 0, 0, 0.25),
              (0, 12, 0, 0, 0, 0, 0.25), NEUTRAL],  # 끄덕끄덕
    "disagree": [(0, 0, 18, 0, 0, 0, 0.25), (0, 0, -18, 0, 0, 0, 0.35),
                 (0, 0, 18, 0, 0, 0, 0.35), NEUTRAL],  # 절레절레
    "excited": [(0, -5, 0, 60, -60, 25, 0.35), (0, -5, 0, -20, 20, -25, 0.5),
                (0, -5, 0, 60, -60, 25, 0.5), NEUTRAL],  # 몸통 돌리기
}


def express(emotion, robot=None):
    """감정 이름을 받아 동작 실행. 모르는 이름이면 neutral. 끝나면 가만히 서 있는 자세로 복귀."""
    robot = robot or get_robot()
    for roll, pitch, yaw, ant_l, ant_r, body, dur in EMOTIONS.get(emotion, EMOTIONS["neutral"]):
        robot.goto_target(
            head=create_head_pose(roll=roll, pitch=pitch, yaw=yaw),
            antennas=np.deg2rad([ant_l, ant_r]),
            body_yaw=np.deg2rad(body),
            duration=dur,
        )


def pick_emotion(text):
    """대화 내용 → 감정 이름 (Gemini가 고름). 실패하면 neutral."""
    from llm import ask_llm  # 늦게 불러서 키 없이도 express만은 쓸 수 있게

    prompt = (f"다음 말에 어울리는 로봇 감정을 아래 목록에서 정확히 한 단어만 골라 답해. 목록: "
              f"{', '.join(EMOTIONS)}\n말: {text}")
    try:
        word = ask_llm(prompt).strip().lower()
    except Exception:  # API 오류여도 로봇은 계속 동작해야 함
        return "neutral"
    return word if word in EMOTIONS else "neutral"


def demo():
    """로봇 없이도 도는 점검 + 로봇 있으면 전 감정 재생."""
    for name, frames in EMOTIONS.items():
        for f in frames:
            assert len(f) == 7 and f[6] > 0, name  # 시간은 양수여야 goto_target이 안 터짐
            assert all(abs(v) <= 70 for v in f[:6]), name  # 각도 안전 한계
    print("키프레임 점검 OK")
    robot = get_robot()
    for name in EMOTIONS:
        print(name)
        express(name, robot)
        time.sleep(0.5)


if __name__ == "__main__":
    demo()
