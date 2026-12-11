# voice.py
# [대화 시작점] Live를 먼저 시도하고, 실패하면 엔터 방식(voice_chat.py)으로 전환함

import asyncio
import os

from dotenv import load_dotenv

from conversation.live_chat import main as live_main
from conversation.voice_chat import talk_once

load_dotenv()


# 엔터 방식으로 대화를 반복함
def run_enter_mode():
    while True:
        input("엔터를 누르면 녹음을 시작합니다. (종료: Ctrl+C)")
        try:
            talk_once()
        except Exception as e:  # 오류가 나도 프로그램을 끄지 않고 다음 질문을 받음
            print(f"오류가 발생했습니다: {str(e)[:100]}")


# Live 대화를 먼저 시도하고, 실패하면 엔터 방식으로 전환함
def run_voice():
    if os.getenv("VOICE_MODE") != "enter":  # .env에 VOICE_MODE=enter이면 Live를 건너뜀
        try:
            asyncio.run(live_main())
        except Exception as e:
            print(f"Live 연결이 끊어져 엔터 방식으로 전환합니다. ({str(e)[:100]})")
    run_enter_mode()


# [단독 실행 테스트] 이 파일만 실행할 때 동작 확인
if __name__ == "__main__":
    try:
        run_voice()
    except KeyboardInterrupt:
        print("대화를 종료합니다.")