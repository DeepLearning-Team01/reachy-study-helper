# voice_chat.py
# [대화 2순위(예비)] 엔터 방식 대화 한 바퀴: 녹음 -> 답 -> 목소리. Live가 끊기면 사용

import time
from conversation.mic import record_until_enter
from conversation.chat import reply_to_voice
from conversation.tts import speak

# 질문 1개를 듣고 음성으로 답함
def talk_once():
    audio = record_until_enter()

    start = time.time()
    heard, answer = reply_to_voice(audio)
    if heard:
        print(f"나: {heard}")
    print(f"딥러닝메이트: {answer}  ({time.time() - start:.1f}초)")

    start = time.time()
    speak(answer)
    print(f"말하기 끝: {time.time() - start:.1f}초")





# [단독 실행 테스트] 이 파일만 실행할 때 동작 확인
if __name__ == "__main__":
    while True:  # Ctrl+C를 누를 때까지 반복
        input("엔터를 누르면 녹음을 시작합니다. (종료: Ctrl+C)")
        try:
            talk_once()
        except Exception as e:  # 오류가 나도 프로그램을 끄지 않고 다음 질문을 받음
            print(f"오류가 발생했습니다: {str(e)[:100]}")