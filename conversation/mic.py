import sounddevice as sd  # 마이크 녹음·스피커 재생

SAMPLE_RATE = 16000  # 1초에 소리를 16000번 측정 (음성 인식에 흔히 쓰는 값임)


# 마이크로 seconds초 동안 녹음해서 소리 데이터(숫자 배열)로 돌려줌
def record(seconds=5):
    print(f"{seconds}초 동안 말해 주세요")
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="int16")
    sd.wait()  # 녹음이 끝날 때까지 기다림
    print("녹음 완료")
    return audio


# 이 파일만 따로 실행했을 때 녹음이 잘 되는지 확인하는 부분 (다른 파일에서 불러 쓸 땐 실행 안 됨)
if __name__ == "__main__":
    audio = record(3)
    print("녹음된 가장 큰 소리 크기:", abs(audio).max())
    print("방금 녹음한 소리를 재생합니다")
    sd.play(audio, SAMPLE_RATE)
    sd.wait()