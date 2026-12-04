import time
from conversation.mic import record_until_enter
from conversation.chat import reply_to_voice
from conversation.tts import speak

# 질문 1개를 듣고 음성으로 답함
def talk_once():
    audio = record_until_enter()

    start = time.time()
    answer = reply_to_voice(audio)
    print(f"딥러닝메이트: {answer}  ({time.time() - start:.1f}초)")

    start = time.time()
    speak(answer)
    print(f"말하기 끝: {time.time() - start:.1f}초")

# 이 파일만 따로 실행했을 때 대화를 계속 이어 가는 부분
if __name__ == "__main__":
    while True:  # Ctrl+C를 누를 때까지 반복
        input("엔터를 누르면 녹음을 시작합니다. (종료: Ctrl+C)")
        try:
            talk_once()
        except Exception as e:  # 오류가 나도 프로그램을 끄지 않고 다음 질문을 받음
            print(f"오류가 발생했습니다: {str(e)[:100]}")