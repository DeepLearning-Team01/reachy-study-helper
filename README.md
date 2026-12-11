# 딥러닝메이트 (Deep learning Mate)

Reachy Mini 시뮬레이터에서 동작하는 대학생용 AI 공부 친구 로봇입니다. 딥러닝 기말 팀 프로젝트입니다.

## 주요 기능
- 실시간 음성 대화: Gemini Live로 말을 듣고 바로 목소리로 답합니다.
- 감정 표현: 감정 단어나 대화 내용에 따라 로봇이 고개와 안테나를 움직입니다. 말하는 동안에도 작게 움직입니다.
- 사진 인식: 웹캠으로 사진을 찍어 보여 준 물건이나 문제에 답합니다.
- 강의자료 질문·퀴즈(RAG): 수업 PDF에서 관련 내용을 찾아 답하거나 퀴즈를 냅니다.
- 포모도로 타이머: 집중·휴식 시간을 재고 끝나면 말로 알려 줍니다.
- 전등 제어: USB 릴레이로 전등을 켜고 끕니다.

## 동작 방식
Gemini Live에 도구(사진, 강의자료, 타이머, 전등, 감정)를 등록해 두고, 사용자의 말에 따라 Live가 필요한 도구를 요청하면 코드가 해당 기능을 실행하고 결과를 돌려줍니다(Tool calling). 사진 인식과 강의자료 요약은 일반 Gemini 모델을 사용합니다.

![코드 구조](assets/architecture.png)

## 폴더 구조
```
conversation/   음성 대화 (live_chat.py: Live 대화와 도구 연결, voice.py: 실행 시작점)
emotion/        감정 동작
vision/         웹캠 촬영과 사진 인식
features/       전등 제어
rag_timer/      강의자료 검색(RAG)과 포모도로 타이머
llm.py          일반 Gemini 호출 (재시도와 예비 모델 전환)
robot.py        로봇 연결
```

## 실행 방법
1. 가상환경을 만들고 패키지를 설치합니다.
   ```
   uv venv .venv --python 3.12
   .\.venv\Scripts\activate
   uv pip install "reachy-mini[mujoco]"
   uv pip install -r requirements.txt
   ```
2. `.env.example`을 참고해 `.env`를 만듭니다. (`LLM_API_KEY`, `LLM_MODEL`, `VOICE_TURN=once`, 전등을 쓰면 `LIGHT_PORT`)
3. 강의자료 검색을 쓰려면 Ollama에 `bge-m3`를 받고, `docs/` 폴더에 PDF를 넣습니다. (PDF는 저작권 때문에 저장소에 포함하지 않습니다.)
4. 다른 터미널에서 시뮬레이터를 켭니다.
   ```
   reachy-mini-daemon --sim
   ```
5. 대화를 시작합니다.
   ```
   python -m conversation.voice
   ```
