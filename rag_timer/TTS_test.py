import time
import numpy as np
import sounddevice as sd
from scipy.signal import resample
from supertonic import TTS

tts_engine = TTS(auto_download=True)
tts_voice = tts_engine.get_voice_style("M1")
# 사용 가능한 화자 목록: 
# ['F1', 'F2', 'F3', 'F4', 'F5', 'M1', 'M2', 'M3', 'M4', 'M5']

def speak(text: str):
    # 입력된 텍스트를, F1 스타일 (여성화자1인듯)과 한국어로 합성해
    # 오디오 파형 배열 wav_array
    # 음성길이 정보 duration 
    # 반환
    wav_array, duration = tts_engine.synthesize(text, 
                    voice_style=tts_voice, 
                    lang="ko")

    # TTS모델 출력 배열에 불필요한 1차원 축이 있으면 제거해서 1차원 배열로 펼치기
    # sounddevice 패키지가 표준적으로 처리하는 32비트 부동소수점 형식으로 변환함
    wav_array = np.squeeze(wav_array).astype(np.float32)

    # 수퍼톤 TTS 모델이 생성한 원본 오디오의 샘플링 레이트(Hz)를 정수형으로 가져옵니다.
    sr = int(tts_engine.sample_rate)

    # ---

    #현재 OS의 기본 오디오 출력 장치(스피커/이어폰)가 지원하는 
    #기본 샘플링 레이트(보통 44100Hz 또는 48000Hz)를 조회합니다.
    target_sr = int(sd.query_devices(kind="output")["default_samplerate"])

    # 장치랑 슈퍼톤의 샘플링 레이트 다른지 판단
    # 다르면 이상해질 수 있어서 조정해야함
    if sr != target_sr:
        #: 재생 시간은 동일하게 유지하면서 목표 샘플레이트(target_sr)에 맞추기 
        # 위해 필요한 새로운 샘플 총개수를 비례식으로 계산합니다.
        num_samples = int(len(wav_array) * target_sr / sr)
        # reample()을 이용해 오디오 파형을 계산된 샘플 수(num_samples)만큼 
        # 리샘플링하고 다시 float32 타입으로 고정합니다.
        wav_array = resample(wav_array, num_samples).astype(np.float32)

    # 전체 오디오의 샘플 개수 나누기 초당 샘플 수 -> 몇초 나오는지
    play_sec = len(wav_array) / target_sr
    #아래는 영향주는게 아니라 예상 시간
    print(f"🔊 재생 중 ({sr}Hz -> {target_sr}Hz, {play_sec:.2f}초): {text}")

    try:
        # 리샘플링된 오디오 배열을 target_sr 속도로 스피커에 재생합니다. 
        # blocking=False로 설정하여 재생이 끝날 때까지 함수를 막지 않고 즉시 다음 줄로 넘어갑니다. 
        # (향후 로봇 모션 스레드와 병행하기 좋은 구조입니다.)
        sd.play(wav_array, samplerate=target_sr, blocking=False)

        # 백그라운드에서 소리가 재생되는 동안, 계산된 재생 시간(play_sec)에 
        # 오디오 버퍼 잔여 출력 여유분 0.2초를 더한 시간만큼 메인 흐름을 대기시킵니다.
        time.sleep(play_sec + 0.2)
    finally:
        # 오디오 재생 스트림을 명시적으로 정지하고 스피커 자원을 해제합니다.
        sd.stop()


if __name__ == "__main__":
    # print("사용 가능한 화자 목록:", tts_engine.voice_style_names)
    speak("안녕하세요. 수퍼톤 음성 출력 테스트입니다.")