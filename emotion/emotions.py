"""감정 표현 (담당: 지학). 사용: from emotion import express; express("happy")

기본은 공식 감정 라이브러리 동작(LIBRARY), 못 받았을 때만 아래 키프레임(EMOTIONS)을 씀.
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
    # 고개 숙이고 있다가 -> 고개를 확 들면서 안테나도 번쩍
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
    "talk": [(6, -6, 0, 35, -35, 0, 0.35), (-6, 2, 0, -10, 10, 0, 0.35),
             (5, -5, 0, 35, -35, 0, 0.35), (-3, 0, 0, 0, 0, 0, 0.35)],  # 말하는 동안 고개·안테나 움직임
}


# 우리 감정 이름 -> 공식 라이브러리(pollen-robotics/reachy-mini-emotions-library) 동작 이름.
# 대화 중에 쓰려고 짧은 것(2~6초)만 골랐음. 바꾸고 싶으면 lib.list_moves()로 이름 확인.
LIBRARY = {
    "happy": "cheerful1", "sad": "downcast1", "surprised": "surprised1", "curious": "inquiring3",
    "thinking": "thoughtful1", "agree": "understanding2", "disagree": "no1", "excited": "enthusiastic1",
}
_lib = False  # False = 아직 안 불러봄, None = 불러오기 실패


def _library():
    global _lib
    if _lib is False:
        try:  # 처음 한 번은 인터넷으로 내려받음(8.5MB). 실패하면 아래 키프레임으로 대신 동작
            from reachy_mini.motion.recorded_move import DEFAULT_EMOTIONS_DATASET, RecordedMoves
            _lib = RecordedMoves(DEFAULT_EMOTIONS_DATASET)
        except Exception as e:
            print(f"[emotion] 공식 라이브러리 못 불러옴, 직접 만든 동작 사용: {e}")
            _lib = None
    return _lib


def express(emotion, robot=None, sound=False):
    """감정 이름을 받아 동작 실행. 모르는 이름이면 neutral. 끝나면 가만히 서 있는 자세로 복귀.

    공식 라이브러리 동작을 우선 쓰고, 없으면 아래 키프레임 표를 씀. sound=True면 동작 소리도 재생.
    """
    robot = robot or get_robot()
    lib = _library() if emotion in LIBRARY else None
    if lib is not None and LIBRARY[emotion] in lib.list_moves():
        robot.play_move(lib.get(LIBRARY[emotion]), initial_goto_duration=0.5, sound=sound)
        emotion = "neutral"  # 동작이 끝난 자세에서 기본 자세로 부드럽게 복귀
    for roll, pitch, yaw, ant_l, ant_r, body, dur in EMOTIONS.get(emotion, EMOTIONS["neutral"]):
        robot.goto_target(
            head=create_head_pose(roll=roll, pitch=pitch, yaw=yaw),
            antennas=np.deg2rad([ant_l, ant_r]),
            body_yaw=np.deg2rad(body),
            duration=dur,
        )


def pick_emotion(text):
    """대화 내용 -> 감정 이름 (Gemini가 고름). 실패하면 neutral."""
    # few-shot: 예시를 같이 보여 주면 비슷한 감정(curious/thinking 등)을 덜 헷갈림
    prompt = (f"로봇이 사용자의 말에 어떤 감정으로 반응할지 목록에서 정확히 한 단어만 골라 답해. 목록: {', '.join(EMOTIONS)}\n\n"
              "말: 맞아! 잘했어\n감정: happy\n"
              "말: 틀렸어, 강의 자료 다시 봐 봐\n감정: disagree\n"
              "말: 내일 시험이라 너무 우울해\n감정: sad\n"
              "말: 이게 뭐야? 처음 보는데\n감정: curious\n"
              "말: 음... 이 내용이 어느 자료에 있었지?\n감정: thinking\n"
              "말: 맞아\n감정: agree\n"
              "말: 대박 나 A+ 받았어!!\n감정: excited\n"
              "말: 헉, 정말?\n감정: surprised\n"
              "말: 시험 날짜가 언제야?\n감정: neutral\n"
              f"말: {text}\n감정:")
    try:
        from llm import ask_llm  # 키가 없거나 불러오기 실패해도 로봇은 계속 동작해야 해서 try 안에서 불러옴

        word = ask_llm(prompt).strip().lower()
    except Exception:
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
