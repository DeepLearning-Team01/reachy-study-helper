# tools/motion_controller.py
import threading
import time
import numpy as np
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

class ReachyMotionController:
    def __init__(self, mini: ReachyMini):
        self.mini = mini
        self.state = "idle"
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_state(self, new_state: str):
        """외부(run_model_with_tools, speak 등)에서 로봇의 감정/상태만 변경"""
        self.state = new_state

    def _loop(self):
        t = 0.0
        while not self._stop_event.is_set():
            if self.state == "thinking":
                # 고민할 때: 고개 갸우뚱 + 위쪽 응시
                roll = 8.0 * np.sin(t * 2.0)
                pitch = -6.0 + 3.0 * np.sin(t * 1.5)
                ant = [0.25 * np.sin(t * 3.0), 0.25 * np.cos(t * 3.0)]

            elif self.state == "looking":
                # tool_vision: 사물을 자세히 보듯 고개를 앞으로 살짝 내밀고 집중
                roll = 0.0
                pitch = 5.0
                ant = [0.4, 0.4]  # 안테나 쫑긋

            elif self.state == "searching":
                # tool_rag: 아래를 보며 자료를 뒤적이는 느낌
                roll = 4.0 * np.sin(t * 4.0)
                pitch = 10.0
                ant = [-0.2 * np.sin(t * 5.0), 0.2 * np.sin(t * 5.0)]

            elif self.state == "happy":
                # 포모도로 시작 등 긍정적 액션: 안테나 신나게 흔들기
                roll = 5.0 * np.sin(t * 6.0)
                pitch = -4.0 * np.abs(np.sin(t * 4.0))
                ant = [0.5 * np.sin(t * 10.0), -0.5 * np.sin(t * 10.0)]

            elif self.state == "speaking":
                # 말할 때: 자연스러운 고개 끄덕임
                roll = 0.0
                pitch = 5.0 * np.sin(t * 3.5)
                ant = [0.3 * np.sin(t * 6.0), -0.3 * np.sin(t * 6.0)]

            else:  # "idle" (대기 상태: 숨쉬듯 미세한 움직임)
                roll = 0.0
                pitch = 1.5 * np.sin(t * 1.0)
                ant = [0.05 * np.sin(t * 1.0), 0.05 * np.sin(t * 1.0)]

            self.mini.set_target(
                head=create_head_pose(roll=roll, pitch=pitch, degrees=True),
                antennas=ant,
            )
            time.sleep(0.05)
            t += 0.05

    def close(self):
        self._stop_event.set()
        self._thread.join(timeout=1.0)
        self.mini.goto_target(
            head=create_head_pose(roll=0, pitch=0, degrees=True),
            antennas=[0.0, 0.0],
            duration=0.3,
        )