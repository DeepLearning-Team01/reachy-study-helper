# mic.py
# [대화 2순위(예비)] 엔터로 시작하고 끝내는 녹음

import sounddevice as sd
import numpy as np

SAMPLE_RATE = 16000  # 1초에 소리를 16000번 측정 (음성 인식에 흔히 쓰는 값)

# 엔터를 다시 한 번 누를 때까지 녹음해서 소리 데이터(숫자 배열)로 돌려줌
def record_until_enter():
    chunks = []  # 녹음된 소리 조각을 모아 두는 목록

    # 마이크에서 소리 조각이 들어올 때마다 자동으로 실행됨
    def save_chunk(indata, frames, time, status):
        chunks.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=save_chunk):
        input("말씀 후 엔터를 누르세요.")  # 엔터를 누를 때까지 녹음이 계속됨
    print("녹음이 완료되었습니다.")
    return np.concatenate(chunks)  # 조각들을 하나로 이어 붙임




# [단독 실행 테스트] 이 파일만 실행할 때 동작 확인
if __name__ == "__main__":
    audio = record_until_enter()
    print("녹음된 가장 큰 소리 크기:", abs(audio).max())
    print("녹음한 소리를 재생합니다.")
    sd.play(audio, SAMPLE_RATE)
    sd.wait()