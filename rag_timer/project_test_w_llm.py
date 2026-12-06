# 공통용 
import io
import os
from dotenv import load_dotenv
import time
import numpy as np
import sounddevice as sd

# for STT
from scipy.io.wavfile import write as wav_write
from faster_whisper import WhisperModel

# for TTS
from scipy.signal import resample
from supertonic import TTS

# for Ollama LLM Model
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
# for tool calling
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage

# for gemini api model
from langchain_google_genai import ChatGoogleGenerativeAI

# fro reachy mini
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

# get configurations
load_dotenv(dotenv_path="./.env")
# import features
from tools.tool_rag import tool_rag
from tools.tool_timer import tool_check_pomodoro_status, tool_start_pomodoro, tool_stop_pomodoro, pomodoro_manager
from tools.tool_emition import ReachyMotionController

WSL2_OLLAMA_BASE_URL = os.getenv("WSL2_OLLAMA_BASE_URL")
WSL2_OLLAMA_MODEL_NAME = os.getenv("WSL2_OLLAMA_MODEL_NAME")
WSL2_EMBEDDING_MODEL_NAME = os.getenv("WSL2_EMBEDDING_MODEL_NAME")

# 형변환 해줄 것
SAMPLE_RATE = int(os.getenv("SAMPLE_RATE"))
SILENCE_THRESHOLD = float(os.getenv("SILENCE_THRESHOLD"))
SILENCE_DURATION = float(os.getenv("SILENCE_DURATION"))

STT_SIZE = os.getenv("FAST_WHISPER_MODEL_SIZE")
STT_DEVICE = os.getenv("FAST_WHISPER_MODEL_DEVICE")
STT_TYPE =  os.getenv("FAST_WHISPER_MODEL_TYPE")

TTS_VOICE_STYLE = os.getenv("TTS_VOICE_STYLE")
# get configuration end

# for gemini api
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME")


llm_mode = os.getenv("USE_GEMINI")

print("IS LLM USE GEMINI API >>>", llm_mode)
if(llm_mode == "true"):
    print("LLM MODEL SETTING .... start - GEMINI API START")
    llm_model = ChatGoogleGenerativeAI(      
        model=GEMINI_MODEL_NAME,
        temperature=0
    )
    print("LLM MODEL SETTING .... start - GEMINI API END")
else:
    # llm model prepare
    print("LLM MODEL SETTING .... start - LOCAL MODEL")
    llm_model = ChatOllama(
        model=WSL2_OLLAMA_MODEL_NAME,
        base_url= WSL2_OLLAMA_BASE_URL,
        temperature= 0
    )
    print("LLM MODEL SETTING .... end - LOCAL MODEL")



# STT setting
print("STT MODEL SETTING ....")
stt_model = WhisperModel(STT_SIZE, device= STT_DEVICE, compute_type= STT_TYPE)
print("STT MODEL SETTING .... end")


# TTS setting
print("TTS SETTING STARTING ")
tts_engine = TTS(auto_download=True)
tts_voice = tts_engine.get_voice_style(TTS_VOICE_STYLE)
print("TTS SETTING END ..")


# 긴딘힌 프롬프트 작성
test_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "너는 친절하고 호기심 많은 데스크톱 로봇 '리치미니'야 \n"
                "사용자와 음성으로 대화하므로 마크다운 기호(*, # 등)은 절대 사용하지 말고, "
                "1~2문장의 자연스러운 한국어 구어체로 간결하게 대답해."
            ),
        ),
        (
            "human",
            "{input}"
        ),
    ]
)

# 테스트 체인 구성
test_chain = test_prompt | llm_model

# 함수 시작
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

## gemini 응답을 바꿔주기 위함
def extract_text_content(content) -> str:
    """LangChain 응답(str 또는 Gemini의 list 블록)에서 순수 텍스트만 추출"""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                texts.append(item["text"])
            elif isinstance(item, str):
                texts.append(item)
        return "".join(texts).strip()
    return str(content).strip()


def speak(text: str):
    if llm_mode == "true":
        text = extract_text_content(text)
        if not text:
            return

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

# 기본적인 stt -> tts 대화가 가능한 ollma 대화용 함수
def test_ollama_think(user_input: str):
    whole_anser = ""
    for chunk in test_chain.stream({"input": user_input}):
        print(chunk.content, end="", flush=True)
        whole_anser += chunk.content
    print("\n")
    return whole_anser


# tool 모음
# 참고로 인자 타입은 적는게 좋음 -> langchain에서 적으면 모델한테 줄때 타입도 알려줌
@tool
def tool_test(item_name: str) -> str:
    """물건명을 받아 할인을 진행하고 최종 결제 금액을 계산합니다.

    Args:
        item_name: 물건명 
    """

    return (
        f"물건 {item_name}의 할인가는 1000만원 입니다."
    )


# 이미지 인식용
# 2. 카메라에서 프레임 1장 캡처 후 Base64 문자열로 변환하는 함수
def capture_camera_base64(camera_index: int = 0) -> str:
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    # 위에꺼 호환성 문제 생기면 아래껄로 실행 (조금 느리긴함)
    # cap = cv2.VideoCapture(camera_index)
    print("카메라 잡힘")
    if not cap.isOpened():
        raise RuntimeError("카메라를 열 수 없습니다. 연결 상태를 확인하세요.")

    try:
        # 카메라 노출 안정화를 위해 초기 몇 프레임 버리기
        for _ in range(5):
            cap.read()

        ret, frame = cap.read()
        if not ret:
            raise RuntimeError("카메라 프레임을 읽어오지 못했습니다.")

        height, width = frame.shape[:2]
        if width > 640:
            new_height = int(height * (640 / width))
            frame = cv2.resize(frame, (640, new_height))

        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buffer).decode("utf-8")
    finally:
        # 중간에 return을 하든 에러가 터지든 무조건 실행되어 카메라 점유 해제
        cap.release()




import base64
import cv2
@tool
def tool_vision(user_question: str) -> str:
    """사용자가 눈앞의 사물, 화면, 주변 모습을 봐달라고 하거나 '이거 뭐야', '내 앞에 뭐 있어', '지금 뭐 보여' 등 시각적인 확인이 필요한 질문을 할 때 카메라로 촬영해 물체를 인식합니다.

    Args:
        user_question: 시각 확인이 필요한 사용자의 원래 질문
    """

    image_b64 = capture_camera_base64(0)
    messages = [
        SystemMessage(
            content=(
                "너는 카메라로 사물을 볼 수 있는 데스크톱 로봇 '리치미니'야. "
                "마크다운 기호(*, # 등) 없이 1~2문장의 자연스러운 한국어 구어체로 "
                "화면에 보이는 핵심 물체가 무엇인지 간결하게 대답해."
            )
        ),
        HumanMessage(
            content=[
                {"type": "text", "text": user_question},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                },
            ]
        ),
    ]

    response = llm_model.invoke(messages)
    return response.content.strip()

pomodoro_manager.set_finish_callback(speak)

tools = [tool_test, tool_vision, tool_rag, tool_start_pomodoro,
        tool_stop_pomodoro, tool_check_pomodoro_status]
tools_by_name = {t.name: t for t in tools}
print(f"tools_by_name >>> ", tools_by_name)

llm_with_tools = llm_model.bind_tools(tools)

TOOL_EMOTION_MAP = {
    "tool_vision": "looking",
    "tool_rag": "searching",
    "tool_start_pomodoro": "happy",
    "tool_stop_pomodoro": "idle",
    "tool_check_pomodoro_status": "thinking",
    "tool_test": "happy",
}



def run_model_with_tools(query: str, motion_controller: ReachyMotionController, max_steps: int = 5) -> str:

    #  SystemMessage(content = 
    #                     "너는 친절하고 호기심 많은 데스크톱 로봇 '리치미니'야 \n"
    #                     "사용자와 음성으로 대화하므로 마크다운 기호(*, # 등)은 절대 사용하지 말고, "
    #                     "1~2문장의 자연스러운 한국어 구어체로 간결하게 대답해. \n"
    #                     "물건의 할인가격을 알고싶다면 tool_test 도구를 호출해."),
    messages = [
        SystemMessage(
            content=
                "너는 친절하고 호기심 많은 데스크톱 로봇 '리치미니'야.\n"
                "사용자와 음성으로 대화하므로 마크다운 기호(*, # 등)는 절대 사용하지 말고, "
                "1~2문장의 자연스러운 한국어 구어체로 간결하게 대답해.\n"
                "네 사전 지식만으로 정확히 답할 수 없거나 계산·조회·외부 동작이 필요한 경우, "
                "절대 추측해서 대답하지 말고 사용 가능한 도구(tools) 목록을 확인해 알맞은 도구를 호출해."
            
        ),
        HumanMessage(content= query),
    ]


    for step in range(max_steps):
        motion_controller.set_state("thinking")
        ai_msg = llm_with_tools.invoke(messages)
        messages.append(ai_msg)
        if not ai_msg.tool_calls:
            if llm_mode == "true":
                return extract_text_content(ai_msg.content)
            else:
                return ai_msg.content

        for tool_call in ai_msg.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            # 감정추가
            emotion = TOOL_EMOTION_MAP.get(tool_name, "thinking")
            motion_controller.set_state(emotion)

            print(f"[Step {step + 1}] 도구 호출 -> {tool_name}({tool_args})")

            selected_tool = tools_by_name.get(tool_name)
            if(selected_tool is None):
                observation = f"오류: {tool_name} 도구를 찾을 수 없습니다."
            else:
                try:
                    observation = selected_tool.invoke(tool_args)
                except Exception as e:
                    observation = f"도구 실행 중 오류 발생 >> {e}"
            messages.append(
                ToolMessage(
                    content=str(observation),
                    tool_call_id = tool_call_id
                )
            )
    return "최대 반복 횟수 도달"




if __name__ == "__main__":
    # print("=== 테스트 1: 사용자 정의 도구 호출 ===")
    # print(run_model_with_tools("스마트폰의 할인가는 얼마인가요?"))
    # print("\n=== 테스트 2:  ===")
    # print(run_model_with_tools("너는 이름이 뭐야?"))

    with ReachyMini() as mini:
        motionctl = ReachyMotionController(mini)
        try:
            while True:
                recorded_audio = record_voice()
                result_text = transcribe(recorded_audio)
                print(f"음성 인식 후 변환 결과 \n {result_text}")
                llm_answer = run_model_with_tools(result_text, motionctl)
                speak(llm_answer)
        except KeyboardInterrupt:
            print("\nSTT 종료")
        finally:
            pomodoro_manager.stop()
            motionctl.close()
            # 오디오 장치(마이크/스피커) 강제 해제
            sd.stop()
            sd._terminate()
            # OpenCV 카메라 리소스 정리
            cv2.destroyAllWindows()