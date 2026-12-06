import io
import time
import numpy as np

import sounddevice as sd
from scipy.io.wavfile import write as wav_write
from faster_whisper import WhisperModel



# Configuration Setting
# 입력 밭는 소리에 대한 샘플링 레이트 Hz (AI추천 - faster_whisper모델에서 학습한 표준 주파수래용)
SAMPLE_RATE = 16000
SILENCE_THRESHOLD = 0.05 # 주변 소음 임계값, 이거 보다 커야 말로 인식 높아질수록 소리가 커야함
SILENCE_DURATION = 3 # 말한 뒤, 해당값의 "초" 동안 임계값보다 낮으면 말 다한것으로 간주.

# Wisper(STT 모델) 모델 로드
# 최초로 실행하면 모델 파일 자동다운로드함 
print("STT 모델 로딩 중....")
stt_model = WhisperModel("small", device="cpu", compute_type= "int8")
print("STT 모델 로딩 완료!")


# 함수 설정
def record_voice() -> np.ndarray:
    print("말을 시작하셔도 좋습니다.")
    audio_chunks = [] # 0.1초마다 수집할 오디오 조각들을 담아둘 빈 리스트
    speaking = False # 상태플래그 -> 사용자가 말 하는중인지 아닌지
    silence_start = None # 말을 멈추는 시각을 기록할 변수임 (스탬프)

    # PC의 기본마이크 장치를 통해서, 오디오 입력 스트림을 염
    # 채널1은 모노, 타입은 float (-1.0 ~ 1.0)사이의 실수 파형을 이용함
    # with as 구문으로 마이크 자원 자동 반납
    with sd.InputStream(samplerate=SAMPLE_RATE, channels = 1, dtype= "float32") as stream:
        while True:
            # 16000 * 0.1 = 1600 -> 0.1분량의 소리를 계속 읽음
            # 두번째 변수는 오버플로우 상태 플래그 -> 안씀
            chunk, _ = stream.read(int(SAMPLE_RATE * 0.1)) # 0.1s 단위로 음성 수집

            # np.linalg.norm(chunk) -> 벡터 크기 구함
            # RMS볼륨 계산식임 -> 소리의 평균 에너지를 구함 (소리 크기 구하는거임)
            volume = np.linalg.norm(chunk) / np.sqrt(len(chunk))

            if volume > SILENCE_THRESHOLD:
                if not speaking: #speaking 이 참이면 <- 말하는 중
                    print("음성이 감지되었습니다. 녹음 중 ....")
                    speaking = True
                silence_start = None
                audio_chunks.append(chunk)
            elif speaking: # False -> 말 안하는 중
                audio_chunks.append(chunk)
                if silence_start is None:
                    silence_start = time.time()
                elif time.time() - silence_start > SILENCE_DURATION:
                    print("듣기 종료, STT 진행")
                    break

    # 0.1 초짜리 소리들을 시간축 (axis = 0)을 기준하여서, 하나의 연속도니 오디오 배열로 붙여서 반환시킴
    return np.concatenate(audio_chunks, axis= 0)

# 위의 소리 numpy 배열을 받아서, STT하고, 그 결과인 문자열을 반환
def transcribe(audio_data: np.ndarray) -> str:
    # 메모리 버퍼에 WAV 형식으로 변환

    # 하드대신 RAM에 저장할 임시 가상 파일 객체 생성
    wav_buffer = io.BytesIO()
    # -1.0 ~ 1.0 사시의 오디오 데이터를 표준 WAV 규격인 16비트 정수(-32768 ~ +32767) 범위로 스케일링하여 변환
    audio_int16 = np.int16(audio_data * 32767)
    # 변환된 정수 배열에 16,000 Hz 샘플링 레이트 헤더 정보를 입힘 -> 가상의 WAV 파일(wav_buffer)에 기록
    wav_write(wav_buffer, SAMPLE_RATE, audio_int16)
    # 위에서 파일(임시-가상)에 썼자늠? -> 커서가 맨 끝에 위치
    # 그래서 이 Whisper 모델(STT모델)이 앞에서 부터 읽을 수 있게, 맨 앞으로 이동시킴
    wav_buffer.seek(0)

    # STT 실행
    # 메모리에 저장된 WAV 버퍼(일종의 가상 파일)을 모델에 전달, 한국어 강제로 음성인식 수행
    # segments 는 인식결과의 문장 및 구절 단위 결과
    # info는 감지 언어 확률등 메타데이터
    segments, info = stt_model.transcribe(wav_buffer, language="ko")

    # segments 객체 안에 들어있는, 각각의 구절 객체에서 텍스트만(.text 임) 꺼내서 이어붙이고, 
    # 불필요한 공백 제거 
    text = "".join([segment.text for segment in segments]).strip()

    # STT 문장 반환
    return text

if __name__ == "__main__":
    try:
        while True:
            recorded_audio = record_voice()
            result_text = transcribe(recorded_audio)
            print(f"음성 인식 후 변환 결과 \n {result_text}")
    except KeyboardInterrupt:
        print("\nSTT 종료")