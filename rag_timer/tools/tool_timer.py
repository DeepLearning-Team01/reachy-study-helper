from typing import Callable, Optional
import threading
from langchain_core.tools import tool
import os

class PomodoroManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.remaining_sec: int = 0
        self.mode: str = "집중"
        self.on_finish: Optional[Callable[[str], None]] = None

    def set_finish_callback(self, callback: Callable[[str], None]):
        self.on_finish = callback

    def start(self, minutes: int, mode: str = "집중") -> str:
        if minutes <= 0:
            return "타이머 시간은 1분 이상으로 설정해 주세요."

        # 기존 타이머가 돌고 있으면 먼저 안전하게 종료
        self.stop()

        with self._lock:
            self._stop_event.clear()
            self.remaining_sec = minutes * 60
            self.mode = mode
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

        return f"{minutes}분 {mode} 타이머를 시작했습니다."

    def _run(self):
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    if self.remaining_sec <= 0:
                        break

                if self._stop_event.wait(timeout=1.0):
                    return

                with self._lock:
                    self.remaining_sec -= 1

            # 취소되지 않고 정상적으로 0초에 도달한 경우
            if not self._stop_event.is_set():
                msg = f"{self.mode} 타이머가 끝났어요! 잠깐 스트레칭할까요?"
                if self.on_finish:
                    self.on_finish(msg)
                else:
                    print(f"\n⏰ [알림] {msg}")
        except Exception as e:
            # 콜백(speak 등)에서 오류가 나더라도 프로그램 전체가 뻗지 않도록 방어
            print(f"\n⚠️ [타이머 오류] 알림 실행 중 예외 발생: {e}")

    def stop(self) -> str:
        with self._lock:
            thread = self._thread
            if not thread or not thread.is_alive():
                return "현재 실행 중인 타이머가 없습니다."
            self._stop_event.set()

        # 데드락 방지를 위해 Lock 밖에서 join 대기
        thread.join(timeout=1.5)
        with self._lock:
            self._thread = None
            self.remaining_sec = 0
        return f"진행 중이던 {self.mode} 타이머를 취소했습니다."

    def status(self) -> str:
        with self._lock:
            if not self._thread or not self._thread.is_alive():
                return "현재 실행 중인 타이머가 없습니다."
            mins, secs = divmod(self.remaining_sec, 60)
            return f"{self.mode} 타이머가 {mins}분 {secs}초 남았습니다."



# 모듈 전역 싱글톤 인스턴스
pomodoro_manager = PomodoroManager()


@tool
def tool_start_pomodoro(minutes: int = 25, mode: str = "집중") -> str:
    """사용자가 포모도로 타이머, 집중 타이머, 휴식 타이머 시작을 요청할 때 호출합니다.

    Args:
        minutes: 타이머 시간(분 단위 정수, 기본값 25, 휴식은 보통 5)
        mode: 타이머 종류 ('집중' 또는 '휴식')
    """
    return pomodoro_manager.start(minutes=minutes, mode=mode)


@tool
def tool_stop_pomodoro() -> str:
    """사용자가 실행 중인 포모도로 타이머를 꺼달라고 하거나 취소·중단을 요청할 때 호출합니다."""
    return pomodoro_manager.stop()


@tool
def tool_check_pomodoro_status() -> str:
    """사용자가 현재 타이머의 남은 시간이나 진행 상태를 물어볼 때 호출합니다."""
    return pomodoro_manager.status()