import threading
import time
import numpy as np
import sounddevice as sd
from scipy.signal import resample
from faster_whisper import WhisperModel
from supertonic import TTS

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

# ==========================================
# 1. 설정 및 로컬 모델 초기화
# ==========================================
SAMPLE_RATE = 16000
SILENCE_THRESHOLD = 0.015
SILENCE_DURATION = 1.2

# STT (Windows 로컬)
stt_model = WhisperModel("small", device="cpu", compute_type="int8")

# TTS (Windows 로컬 - 수퍼톤 온디바이스)
tts_engine = TTS(auto_download=True)
tts_voice = tts_engine.get_voice_style("F1")  # F1, F2, M1, M2 등 선택

# LLM (WSL2의 Ollama 서버 연결)
# WSL2 localhost 포워딩이 작동하면 http://localhost:11434 그대로 사용
# 만약 연결 거부 시 WSL2 IP(예: http://172.x.x.x:11434)로 변경
llm = ChatOllama(
    model="gemma4:e4b",  # 사양에 따라 gemma4:e2b 선택 가능
    base_url="http://localhost:11434",
    temperature=0.7,
)

# ==========================================
# 2. LangChain 대화 체인 및 메모리 구성
# ==========================================
prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "너는 친절하고 호기심 많은 데스크톱 로봇 '리치미니'야. "
        "사용자와 음성으로 대화하므로 마크다운 기호(*, # 등)는 절대 쓰지 말고, "
        "1~2문장의 자연스러운 한국어 구어체로 간결하게 대답해."
    )),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

chain = prompt | llm

# 세션별 대화 기억 저장소
store = {}
def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

conversation_chain = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

# ==========================================
# 3. VAD(녹음) 및 STT
# ==========================================
def record_until_silence() -> np.ndarray:
    print("\n🎤 듣고 있습니다... 말씀해 주세요.")
    audio_chunks = []
    speaking = False
    silence_start = None

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
        while True:
            chunk, _ = stream.read(int(SAMPLE_RATE * 0.1))
            volume = np.linalg.norm(chunk) / np.sqrt(len(chunk))

            if volume > SILENCE_THRESHOLD:
                if not speaking:
                    print("🗣️ 음성 감지됨...")
                    speaking = True
                silence_start = None
                audio_chunks.append(chunk)
            elif speaking:
                audio_chunks.append(chunk)
                if silence_start is None:
                    silence_start = time.time()
                elif time.time() - silence_start > SILENCE_DURATION:
                    print("⏹️ 발화 종료, 생각 중...")
                    break

    return np.concatenate(audio_chunks, axis=0)


def speech_to_text(audio_data: np.ndarray) -> str:
    audio_1d = np.clip(audio_data.flatten(), -1.0, 1.0).astype(np.float32)
    segments, _ = stt_model.transcribe(audio_1d, language="ko")
    return "".join([seg.text for seg in segments]).strip()

# ==========================================
# 4. 로컬 TTS (Supertonic) & 리치미니 모션
# ==========================================
def speak_with_motion(mini: ReachyMini, text: str):
    # 1. Supertonic으로 오디오 파형(numpy array)과 샘플레이트 생성
    wav_array, sr = tts_engine.synthesize(text, voice_style=tts_voice, lang="ko")
    wav_array = np.squeeze(wav_array).astype(np.float32)
    sr = int(np.squeeze(sr))

    # 2. ReachyMini 오디오 출력 샘플레이트에 맞춰 리샘플링
    target_sr = mini.media.get_output_audio_samplerate()
    if sr != target_sr:
        num_samples = int(len(wav_array) * target_sr / sr)
        wav_array = resample(wav_array, num_samples).astype(np.float32)

    stop_motion = threading.Event()

    def animate_robot():
        t = 0.0
        while not stop_motion.is_set():
            ant_left = 0.3 * np.sin(t * 6.0)
            ant_right = -0.3 * np.sin(t * 6.0)
            pitch = 5.0 * np.sin(t * 3.0)
            mini.set_target(
                head=create_head_pose(pitch=pitch, degrees=True),
                antennas=[ant_left, ant_right],
            )
            time.sleep(0.05)
            t += 0.05

        mini.goto_target(
            head=create_head_pose(pitch=0, degrees=True),
            antennas=[0.0, 0.0],
            duration=0.5,
        )

    motion_thread = threading.Thread(target=animate_robot, daemon=True)
    motion_thread.start()

    try:
        # 3. 파일 생성 없이 NumPy 배열 청크를 리치미니로 직접 스트리밍 푸시
        mini.media.start_playing()
        chunk_size = 1024
        for i in range(0, len(wav_array), chunk_size):
            chunk = wav_array[i:i + chunk_size]
            mini.media.push_audio_sample(chunk)
            time.sleep(len(chunk) / target_sr)
        time.sleep(0.2)
    finally:
        mini.media.stop_playing()
        stop_motion.set()
        motion_thread.join(timeout=1.0)

# ==========================================
# 5. 메인 실행 루프
# ==========================================
def main():
    print("리치미니 시뮬레이터 연결 중...")
    with ReachyMini() as mini:
        print("✅ 연결 완료! LangChain + Gemma4 로컬 음성 대화를 시작합니다.")
        try:
            while True:
                audio = record_until_silence()
                user_text = speech_to_text(audio)
                if not user_text:
                    continue
                print(f"👤 사용자: {user_text}")

                # LangChain 체인 호출 (세션 ID로 대화 이력 자동 관리)
                response = conversation_chain.invoke(
                    {"input": user_text},
                    config={"configurable": {"session_id": "reachy_session_1"}}
                )
                reply_text = response.content.strip()
                print(f"🤖 리치미니: {reply_text}")

                speak_with_motion(mini, reply_text)
        except KeyboardInterrupt:
            print("\n대화를 종료합니다.")

if __name__ == "__main__":
    main()