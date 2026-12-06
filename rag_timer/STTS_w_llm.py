import io
import time
import numpy as np
import sounddevice as sd
# 위 4개는 공통 (STT, TTS)

# STT 용
from scipy.io.wavfile import write as wav_write
from faster_whisper import WhisperModel

# TTS용
from scipy.signal import resample
from supertonic import TTS

# Ollam 사용 용도
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# 리치미니 용
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

#
# 필요 경로(ollama 관련 경로) 선언하기
embedding_model_name = "bge-m3"
llm_model_name = "gemma4:e4b"
wsl2_ollama_base_url = "http://127.0.0.1:11434"


# STT 모델 준비  --------------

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

# TTS 모델 준비  --------------

print("TTS 준비중 ..")
tts_engine = TTS(auto_download=True)
tts_voice = tts_engine.get_voice_style("M1")
# 사용 가능한 화자 목록: 
# ['F1', 'F2', 'F3', 'F4', 'F5', 'M1', 'M2', 'M3', 'M4', 'M5']
print("TTS 준비 완료 ..")




llm_model = ChatOllama(
    model=llm_model_name,
    base_url=wsl2_ollama_base_url,
    temperature=0
)

test_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "너는 친절하고 호기심 많은 데스크톱 로봇 '리치미니'야. \n"
                "사용자와 음성으로 대화하므로 마크다운 기호(*, # 등)는 절대 쓰지 말고, "
                "1~2문장의 자연스러운 한국어 구어체로 간결하게 대답해."
            ),
        ),
        ("human", 
         "{input}"),
    ]
)

test_chain = test_prompt | llm_model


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


def test_fucntion_stt_tts_ollama(user_input: str):
    whole_answer = ""
    for chunk in test_chain.stream({"input": user_input}):
        print(chunk.content, end="", flush= True)
        whole_answer += chunk.content
    print("\n")
    return whole_answer



if __name__ == "__main__":
    try:
        while True:
            recorded_audio = record_voice()
            result_text = transcribe(recorded_audio)
            print(f"음성 인식 후 변환 결과 \n {result_text}")
            llm_answer = test_fucntion_stt_tts_ollama(result_text)
            speak(llm_answer)
    except KeyboardInterrupt:
        print("\nSTT 종료")