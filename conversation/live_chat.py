# live_chat.py
# [대화 1순위] Gemini Live 실시간 음성 대화. 실행은 voice.py를 통해 함

import asyncio
import os
import time

import sounddevice as sd
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("LLM_API_KEY"), http_options={"api_version": "v1beta"})

MODEL = "gemini-3.8-live"
IN_RATE = 16000  # 마이크로 보내는 소리의 초당 측정 횟수
OUT_RATE = 24000  # 모델이 보내 주는 소리의 초당 측정 횟수
CHUNK = 1024  # 한 번에 보내는 소리 조각 크기
LISTEN_LIMIT = 15  # once 방식에서 엔터 후 듣기를 유지하는 최대 시간(초)
TOOL_EMOTION_SKIP = 5  # 감정 외 도구가 불린 뒤 이 시간(초) 동안은 감정 동작을 건너뜀
KEYWORD_EMOTION_HOLD = 8  # 키워드로 감정 동작을 한 뒤 이 시간(초) 동안은 모델의 감정 동작을 건너뜀

EMOTION_NAMES = ["neutral", "happy", "sad", "surprised", "curious", "thinking", "agree", "disagree", "excited"]  # 로봇이 할 수 있는 감정 동작
TIMER_TOOLS = ("start_timer", "stop_timer", "check_timer", "pause_timer", "resume_timer")  # 타이머 도구 이름

# 사용자의 말에 이 단어가 있으면 모델 판단 없이 바로 감정 동작을 함 (위에서부터 먼저 맞는 것 하나만)
EMOTION_KEYWORDS = [
    ("sad", ["좋지 않", "안 좋아", "걱정", "싫어", "힘들어", "우울", "슬퍼", "속상"]),
    ("excited", ["대박", "신나"]),
    ("happy", ["고마워", "고맙", "너 좋아", "너무 좋아", "정말 좋아", "기뻐", "맞혔", "맞췄", "잘했"]),
    ("surprised", ["헉", "벌써"]),
    ("curious", ["이게 뭐야", "이거 뭐야", "이건 뭐야"]),
    ("thinking", ["모르겠", "헷갈"]),
    ("agree", ["그렇구나", "알겠어"]),
]

CONFIG = {
    "response_modalities": ["AUDIO"],  # 답을 소리로 받음
    "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": "Kore"}}},
    "input_audio_transcription": {},  # 내가 한 말을 글자로도 받음
    "output_audio_transcription": {},  # 모델이 한 말을 글자로도 받음
    "realtime_input_config": {"activity_handling": "NO_INTERRUPTION"},  # 소음이 들려도 로봇 대답이 끊기지 않게 함
    "system_instruction": "너는 대학생 곁에서 공부를 함께하는 공부 친구 로봇 '딥러닝메이트'야. 이름은 딥러닝 수업에서 따왔지만 딥러닝만 다루지 않아. 네 이름을 말할 때는 '딥, 러닝메이트'처럼 딥 뒤에서 살짝 쉬고 말해. 다른 과목이나 일상 질문에도 거절하지 말고 아는 대로 답해. '딥러닝 질문에만 답할 수 있다'처럼 범위를 이유로 거절하는 말은 절대 하지 마. 한국어로 두 문장 이내로 짧게 답해. 사용자의 말에 고마움, 기쁨, 슬픔, 놀람, 궁금함 같은 감정이 분명히 담겨 있을 때만 play_emotion 도구로 감정 동작을 해. 정보만 묻는 질문에는 감정 도구를 부르지 마. 감정 도구를 부르더라도 대답은 멈추지 마. 타이머, 사진, 강의자료 도구는 부르기 전에 말하지 말고, 결과를 받은 뒤에 한 번만 대답해. 사용자가 무언가를 보여 주며 물어보거나, 자기 모습이나 들고 있는 것처럼 눈으로 봐야 답할 수 있는 걸 묻거나, 문제를 풀어 달라고 하면 look 도구를 불러. 사용자가 딥러닝 수업 내용을 물어보거나 강의자료로 퀴즈를 내 달라고 하면 search_lecture 도구를 불러. 도구 결과가 답이니 두 문장 이내로 그대로 말해. 결과에 정답이 있으면 문제만 말하고, 정답은 사용자가 답한 뒤에 알려 줘. 타이머를 시작해 달라고 하면 start_timer, 취소해 달라고 하면 stop_timer, 남은 시간을 물으면 check_timer, 잠깐 멈춰 달라고 하면 pause_timer, 다시 이어서 하자고 하면 resume_timer 도구를 불러. 시간을 묻는 말에는 check_timer, 멈춰 달라는 말에만 pause_timer를 불러. 타이머 도구를 부른 뒤에는 감정 도구를 부르지 말고, 결과를 말로 먼저 알려. 감정 도구는 타이머 요청을 대신하지 못하니, 타이머에 관한 말에는 감정 도구 말고 반드시 타이머 도구를 불러. 타이머 시간이 초 단위면 seconds에, 분 단위면 minutes에 넣고, 1분 30초처럼 섞여 있으면 둘 다 넣어. 사용자가 불이나 전등, 스탠드를 켜 달라고 하면 light 도구를 action on으로, 꺼 달라고 하면 action off로 불러. 어둡다고 하면 켜고, 눈부시다고 하면 꺼. 전등에 관한 질문이나 설명 요청에는 도구를 부르지 마. light 도구는 부르기 전에 말하지 말고 결과를 받은 뒤에 한 번만 짧게 대답해. 전등 도구를 부른 뒤에는 감정 도구를 부르지 마.",
    "tools": [
        {"google_search": {}},
        {
            "function_declarations": [
                {
                    "name": "play_emotion",
                    "description": (
                        "로봇이 감정 동작을 한다. neutral 평온, happy 기쁨, sad 슬픔, surprised 놀람, curious 궁금함, thinking 생각 중, "
                        "agree 동의(끄덕임), disagree 반대(고개 젓기), excited 신남. 사용자의 말에 감정이 분명할 때만 부른다. "
                        "예: '맞아! 잘했어' happy, '고마워' happy, '틀렸어, 강의 자료 다시 봐 봐' disagree, '내일 시험이라 너무 우울해' sad, "
                        "'이게 뭐야? 처음 보는데' curious, '음... 이 내용이 어느 자료에 있었지?' thinking, '맞아' agree, "
                        "'대박 나 A+ 받았어!!' excited, '헉, 정말?' surprised. "
                        "'시험 날짜가 언제야?', '파스타 조리법 알려 줘'처럼 정보만 묻는 질문에는 부르지 않는다."
                    ),
                    "behavior": "NON_BLOCKING",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {"name": {"type": "STRING", "enum": EMOTION_NAMES}},
                        "required": ["name"],
                    },
                },
                {
                    "name": "look",
                    "description": "노트북 카메라로 사진 한 장을 찍어 눈앞의 물건이나 문제를 보고 답한다. '이게 뭐야?', '내가 들고 있는 거 뭐야?', '내 안경 어때?', '이 문제 풀어 줘'처럼 눈으로 봐야 답할 수 있는 질문이면 부른다.",
                    "behavior": "BLOCKING",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {"question": {"type": "STRING", "description": "사진에 대해 물어볼 질문"}},
                        "required": ["question"],
                    },
                },
                {
                    "name": "search_lecture",
                    "description": "딥러닝 수업 강의자료(DNN 용어, CNN, 자연어처리, RAG)에서 질문과 관련된 내용을 찾는다. 수업 내용 질문이나 강의자료 퀴즈를 낼 때 부른다.",
                    "behavior": "BLOCKING",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {"query": {"type": "STRING", "description": "사용자의 질문이나 요청 그대로. 예: 풀링이 뭐야, CNN 퀴즈 내 줘"}},
                        "required": ["query"],
                    },
                },
                {
                    "name": "light",
                    "description": "책상 위 USB 스탠드(전등)를 켜거나 끈다. 사용자가 불·전등·조명·스탠드를 켜 달라거나 꺼 달라고 할 때, 또는 어둡다·눈부시다고 할 때 부른다. 전등에 관한 질문이나 이야기에는 부르지 않는다.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {"action": {"type": "STRING", "enum": ["on", "off"], "description": "켜면 on, 끄면 off"}},
                        "required": ["action"],
                    },
                },
                {
                    "name": "start_timer",
                    "description": "포모도로(집중) 타이머나 휴식 타이머를 시작한다.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "minutes": {"type": "INTEGER", "description": "타이머 시간 중 분. 집중은 보통 25, 휴식은 보통 5"},
                            "seconds": {"type": "INTEGER", "description": "타이머 시간 중 초. 30초 타이머면 30"},
                            "mode": {"type": "STRING", "enum": ["집중", "휴식"]},
                        },
                    },
                },
                {"name": "stop_timer", "description": "실행 중인 타이머를 취소한다."},
                {"name": "check_timer", "description": "사용자가 '몇 분 남았어', '얼마나 남았어', '몇 초 남았어'처럼 남은 시간을 물을 때만 부른다. 타이머는 멈추지 않는다."},
                {"name": "pause_timer", "description": "사용자가 '일시정지', '잠깐 멈춰 줘'라고 분명히 말했을 때만 부른다. 남은 시간을 묻는 말에는 부르지 않는다."},
                {"name": "resume_timer", "description": "일시정지한 타이머를 남은 시간부터 다시 시작한다."},
            ]
        }
    ],
}

# .env의 VOICE_TURN: button은 엔터로 말 시작·끝, once는 엔터로 말 시작(끝은 자동), 없으면 항상 자동
VOICE_TURN = os.getenv("VOICE_TURN")
PUSH_TO_TALK = VOICE_TURN == "button"
ENTER_ONCE = VOICE_TURN == "once"

if PUSH_TO_TALK:  # 자동 말 감지를 끄고 말 시작·끝을 직접 알림
    CONFIG["realtime_input_config"]["automatic_activity_detection"] = {"disabled": True}

state = { # 지금 하는 일을 기록해서 서로 겹치지 않게 함
    "mute_until": 0.0,
    "talking": False,
    "listening": False,
    "listen_start": 0.0,
    "last_tool": 0.0,
    "tool_running": False,
    "moving": False,
    "heard": "",  # 이번 차례에 사용자가 한 말을 모아 둠
    "keyword_done": False,  # 이번 차례에 키워드 감정 동작을 했는지
    "keyword_time": 0.0,  # 키워드 감정 동작을 한 시각
    "emotion_wait": False,  # 감정 동작이 말하기 동작이 끝나기를 기다리는 중인지
    "notice_pending": False,  # 타이머 알림을 아직 말하지 않았는지
}


# 마이크 소리를 조각내어 모델에 보냄
async def send_mic(session, loop):
    queue = asyncio.Queue()

    def on_audio(indata, frames, time, status):
        loop.call_soon_threadsafe(queue.put_nowait, bytes(indata))

    with sd.RawInputStream(samplerate=IN_RATE, channels=1, dtype="int16", blocksize=CHUNK, callback=on_audio):
        while True:
            chunk = await queue.get()
            if (PUSH_TO_TALK or ENTER_ONCE) and not state["listening"]:
                continue  # 엔터를 누른 동안에만 소리를 보냄
            if ENTER_ONCE and time.time() - state["listen_start"] > LISTEN_LIMIT:
                state["listening"] = False
                print("듣기 시간이 지났습니다. 엔터를 눌러 다시 시작하세요.")
                continue
            if time.time() < state["mute_until"]:
                continue  # 로봇이 말하는 동안에는 마이크 소리를 보내지 않음
            await session.send_realtime_input(audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000")) # 마이크 소리를 live로 보냄


# 엔터를 누르면 듣기를 시작하고, 한 번 더 누르면 종료함 (button 방식, .env VOICE_TURN=button일 때 사용)
async def push_to_talk(session):
    while True:
        await asyncio.to_thread(input, "엔터를 누르면 말하기를 시작합니다.")
        state["listening"] = True
        await session.send_realtime_input(activity_start=types.ActivityStart())
        await asyncio.to_thread(input, "말씀 후 엔터를 누르세요.")
        state["listening"] = False
        await session.send_realtime_input(activity_end=types.ActivityEnd())


# 엔터를 누르면 듣기를 시작함 + 자동으로 듣기를 종료함 (once 방식, 우리가 시연에서 사용하는 방식.)
async def enter_to_listen():
    while True:
        await asyncio.to_thread(input, "엔터를 누르면 듣기를 시작합니다.")
        while state["notice_pending"] or state["talking"] or time.time() < state["mute_until"]:
            await asyncio.sleep(0.2)  # 타이머 알림을 말하는 중이면 끝날 때까지 기다림 (안 겹치게)
        state["listening"] = True
        state["listen_start"] = time.time()
        print("듣고 있습니다. 말씀하세요.")
        while state["listening"]:
            await asyncio.sleep(0.2)  # 듣기가 끝날 때까지 기다림
        while state["tool_running"] or state["talking"] or time.time() < state["mute_until"]:
            await asyncio.sleep(0.2)  # 사진·강의자료 도구와 로봇의 답이 끝날 때까지 기다림


# 로봇에 감정 동작을 실행시킴 (다른 동작이 끝난 뒤에 함)
async def do_express(name):
    state["emotion_wait"] = True  # 말하기 동작에게 감정 동작이 기다린다고 알림
    while state["moving"]:
        await asyncio.sleep(0.1)  # 말하기 동작이 끝난 뒤에 감정 동작을 함
    state["emotion_wait"] = False
    state["moving"] = True
    try:
        from emotion import express  # 시뮬레이터가 꺼져 있으면 이 줄 이후에서 오류가 날 수 있음

        await asyncio.to_thread(express, name)
    except Exception as e:
        print(f"(감정 동작 실패: {str(e)[:80]})")
    state["moving"] = False


# 사용자의 말에서 감정 키워드를 찾아 감정 이름을 돌려줌 (없으면 None)
def find_keyword_emotion(text):
    plain = text.replace(" ", "") # 띄어쓰기 제거
    for name, words in EMOTION_KEYWORDS:
        if any(word.replace(" ", "") in plain for word in words):
            return name
    return None


# 키워드로 찾은 감정 동작을 실행함
async def run_keyword_emotion(name):
    print(f"(감정 동작: {name}, 키워드)")
    await do_express(name)


# 모델이 부른 감정 동작을 실행함 (다른 도구나 키워드 동작 직후에는 동작하지 않음)
async def run_emotion(session, call):
    name = (call.args or {}).get("name", "neutral")
    near_tool = time.time() - state["last_tool"] < TOOL_EMOTION_SKIP
    near_keyword = time.time() - state["keyword_time"] < KEYWORD_EMOTION_HOLD
    skip = near_tool or near_keyword
    spoke = state["talking"] or time.time() < state["mute_until"]
    if not skip:
        print(f"(감정 동작: {name})")
    extra = {}
    if near_tool or spoke:
        extra["scheduling"] = types.FunctionResponseScheduling.SILENT  # 이미 말하는 중이면 조용히 알려 대답이 반복되지 않게 함
    await session.send_tool_response(
        function_responses=[types.FunctionResponse(id=call.id, name=call.name, response={"result": "ok"}, **extra)]
    )
    if skip:
        return
    await do_express(name)



# 로봇이 말하는 동안 고개와 안테나를 계속 움직임 (다른 동작 중이면 건너뜀, 감정 동작이 기다리면 멈춤)
async def run_talk():
    if state["moving"]:
        return
    state["moving"] = True
    try:
        from emotion import express

        while state["talking"] and not state["emotion_wait"]:
            await asyncio.to_thread(express, "talk")
    except Exception as e:
        print(f"(말하기 동작 실패: {str(e)[:80]})")  # 시뮬레이터가 꺼져 있어도 대화는 계속함
    state["moving"] = False


# 모델이 부른 타이머 도구를 실행하고 결과를 모델에 돌려줌
async def run_timer(session, call):
    from rag_timer.tools.tool_timer import pomodoro_manager

    args = call.args or {}
    if call.name == "start_timer":
        minutes = int(args.get("minutes", 0))
        seconds = int(args.get("seconds", 0))
        if "minutes" not in args and "seconds" not in args:
            minutes = 25  # 시간을 말하지 않으면 기본 25분
        result = await asyncio.to_thread(pomodoro_manager.start, minutes, args.get("mode", "집중"), seconds)
    elif call.name == "stop_timer":
        result = await asyncio.to_thread(pomodoro_manager.stop)
    elif call.name == "pause_timer":
        result = await asyncio.to_thread(pomodoro_manager.pause)
    elif call.name == "resume_timer":
        result = await asyncio.to_thread(pomodoro_manager.resume)
    else:
        result = await asyncio.to_thread(pomodoro_manager.status)
    print(f"(타이머: {result})")
    await session.send_tool_response(
        function_responses=[types.FunctionResponse(id=call.id, name=call.name, response={"result": result})]
    )
    state["mute_until"] = time.time() + 3.0  # 결과를 받은 모델이 말을 시작할 때까지 잠깐 기다림


# 모델이 부른 전등 도구를 실행하고 결과를 모델에 돌려줌 (.env의 LIGHT_PORT가 비어 있으면 연습 모드)
async def run_light(session, call):
    action = (call.args or {}).get("action", "on")
    done, practice = ("전등을 켰어요.", "연습 모드라 실제 전등은 켜지지 않았어요.") if action == "on" else ("전등을 껐어요.", "연습 모드라 실제 전등은 꺼지지 않았어요.")
    try:
        from features.light import light_off, light_on

        await asyncio.to_thread(light_on if action == "on" else light_off)
        result = done if os.getenv("LIGHT_PORT") else practice
        print(f"(전등: {action})")
    except Exception as e:  # 포트가 틀렸거나 릴레이가 안 꽂혀 있어도 대화는 계속 돼야 함
        result = "전등이 연결되어 있지 않아요."
        print(f"(전등 실패: {str(e)[:80]})")
    await session.send_tool_response(
        function_responses=[types.FunctionResponse(id=call.id, name=call.name, response={"result": result})]
    )
    state["mute_until"] = time.time() + 3.0  # 결과를 받은 모델이 말을 시작할 때까지 잠깐 기다림


# 모델이 부른 강의자료 검색 도구를 실행하고 찾은 내용을 모델에 돌려줌
async def run_rag(session, call):
    query = (call.args or {}).get("query", "")
    print(f"(강의자료 검색: {query})")
    start = time.time()
    try:
        from llm import ask_llm
        from rag_timer.tools.tool_rag import search_lectures

        context = await asyncio.to_thread(search_lectures, query)
        prompt = (
            "아래 강의자료 내용에 질문의 답이 있으면 그 내용만 근거로 한국어로 답해. 설명이면 두 문장 이내로 짧게 답해. "
            "퀴즈 요청이면 코드나 그림을 봐야 하는 문제는 피하고 개념을 묻는 문제로 '문제: ...' 한 줄과 '정답: ...' 한 줄로 써. "
            "강의자료에 질문의 답이 없으면 '강의자료에는 없지만'으로 시작해서, 알고 있는 내용으로 두 문장 이내로 답해.\n\n"
            f"[강의자료]\n{context}\n\n[질문 또는 요청]\n{query}"
        )
        result = await asyncio.to_thread(ask_llm, prompt) # 일반 Gemini
    except Exception as e:
        result = "강의자료를 찾지 못했어요."
        print(f"(강의자료 검색 실패: {str(e)[:80]})")
    print(f"(강의자료 답: {str(result)[:60]}) ({time.time() - start:.1f}초)")
    await session.send_tool_response(
        function_responses=[
            types.FunctionResponse(
                id=call.id,
                name=call.name,
                response={"result": result},
            )
        ]
    )
    state["mute_until"] = time.time() + 3.0  # 결과를 받은 모델이 말을 시작할 때까지 잠깐 기다림
    state["tool_running"] = False


# 모델이 부른 사진 도구를 실행하고 결과를 모델에 돌려줌
async def run_look(session, call):
    question = (call.args or {}).get("question", "이게 뭐야?")
    print("(사진을 찍고 있습니다.)")
    start = time.time()
    try:
        from vision.look import look_and_answer
        answer = await asyncio.to_thread(look_and_answer, question)
    except Exception as e:
        answer = "사진을 보지 못했어요."
        print(f"(사진 인식 실패: {str(e)[:80]})")
    print(f"(사진 답: {str(answer)[:60]}) ({time.time() - start:.1f}초)")
    await session.send_tool_response(
        function_responses=[types.FunctionResponse(id=call.id, name=call.name, response={"result": answer})]
    )
    state["mute_until"] = time.time() + 3.0  # 결과를 받은 모델이 말을 시작할 때까지 잠깐 기다림
    state["tool_running"] = False

# 사용자의 말, 로봇의 대답, 도구가 모두 끝날 때까지 기다렸다가 타이머 알림을 모델에 보냄
async def send_notice(session, msg):
    while (
        state["listening"]  # 사용자가 말하는 중
        or state["heard"]  # 사용자가 말을 마쳤지만 아직 로봇 대답이 끝나지 않음
        or state["talking"]
        or state["tool_running"]
        or time.time() < state["mute_until"]
    ):
        await asyncio.sleep(0.2)
    print(f"\n⏰ [알림] {msg}")
    text = f"[알림] {msg} 도구는 부르지 말고 말로만, 사용자에게 알려 주고, 집중이 끝났으면 5분 휴식을 시작할지, 휴식이 끝났으면 다시 집중할지 물어봐 줘. 두 문장 이내로 말해."
    await session.send_realtime_input(text=text)
    state["mute_until"] = time.time() + 3.0  # 알림을 받은 모델이 말을 시작할 때까지 잠깐 기다림
    state["notice_pending"] = False


# Live가 보내는 건 전부 여기로 들어오는 중심부
async def receive(session):
    with sd.RawOutputStream(samplerate=OUT_RATE, channels=1, dtype="int16") as speaker:
        while True:
            async for response in session.receive():
                if response.tool_call: # 도구 주문
                    calls = response.tool_call.function_calls
                    if any(call.name != "play_emotion" for call in calls):
                        state["last_tool"] = time.time()  # 감정 외 도구가 불린 시각을 기록함
                        state["listening"] = False  # 도구가 일하는 동안에는 듣기를 닫음
                    if any(call.name in ("look", "search_lecture") for call in calls):
                        state["tool_running"] = True  # 사진·강의자료 결과가 나올 때까지 다음 질문을 받지 않음
                    for call in calls:
                        if call.name == "look":
                            asyncio.create_task(run_look(session, call))
                        elif call.name == "search_lecture":
                            asyncio.create_task(run_rag(session, call))
                        elif call.name in TIMER_TOOLS:
                            asyncio.create_task(run_timer(session, call))
                        elif call.name == "light":
                            asyncio.create_task(run_light(session, call))
                        else:
                            asyncio.create_task(run_emotion(session, call))
                content = response.server_content # 대답
                if content is None:
                    continue
                if content.interrupted:
                    print("(끼어들기)")
                if content.input_transcription and content.input_transcription.text: # 내가 한 말
                    print("나:", content.input_transcription.text)
                    state["heard"] += content.input_transcription.text # 조각조각 온 말을 이어 붙임
                    if not state["keyword_done"]:
                        name = find_keyword_emotion(state["heard"])
                        if name:
                            state["keyword_done"] = True
                            state["keyword_time"] = time.time()
                            asyncio.create_task(run_keyword_emotion(name))
                if content.output_transcription and content.output_transcription.text and "<no speech>" not in content.output_transcription.text:
                    if not state["talking"]: # 로봇이 한 말
                        print("딥러닝메이트: ", end="")
                        state["talking"] = True
                        asyncio.create_task(run_talk())
                    print(content.output_transcription.text, end="", flush=True)
                if content.turn_complete:
                    state["heard"] = ""  # 다음 차례에 들을 말을 새로 모음
                    state["keyword_done"] = False
                if content.turn_complete and state["talking"]:
                    print()
                    state["talking"] = False
                if content.model_turn:
                    for part in content.model_turn.parts:
                        if part.inline_data:
                            await asyncio.to_thread(speaker.write, part.inline_data.data)
                            state["mute_until"] = time.time() + 1.0 # 에코 방지
                            if ENTER_ONCE:
                                state["listening"] = False  # 답이 시작되면 듣기를 닫음


async def main():
    loop = asyncio.get_running_loop()
    try:
        from rag_timer.tools.tool_rag import build_index

        print("(강의자료를 불러오고 있습니다.)")
        await asyncio.to_thread(build_index)  # 대화를 시작하기 전에 강의자료 검색기를 준비함
    except Exception as e:
        print(f"(강의자료 불러오기 실패: {str(e)[:80]})")
    async with client.aio.live.connect(model=MODEL, config=CONFIG) as session: # gemini-3.8-live 연결
        try:
            from rag_timer.tools.tool_timer import pomodoro_manager

            def notify(msg):  # 타이머가 끝나면 로봇의 대답이 끝난 뒤 모델에게 글자로 알려 말하게 함
                state["notice_pending"] = True  # 알림을 말하기 전까지 새 질문을 받지 않음
                asyncio.run_coroutine_threadsafe(send_notice(session, msg), loop)

            pomodoro_manager.set_finish_callback(notify)
        except Exception as e:
            print(f"(타이머 알림 연결 실패: {str(e)[:80]})")
        if PUSH_TO_TALK:
            print("버튼 방식으로 대화를 시작합니다. (종료: Ctrl+C)")
        elif ENTER_ONCE:
            print("엔터 한 번 방식으로 대화를 시작합니다. (종료: Ctrl+C)")
        else:
            print("대화를 시작합니다. 말씀하세요. (종료: Ctrl+C)")
        tasks = [send_mic(session, loop), receive(session)] # 마이크 보내기, 대답 받기
        if PUSH_TO_TALK:
            tasks.append(push_to_talk(session))
        if ENTER_ONCE:
            tasks.append(enter_to_listen()) # 엔터로 받기
        await asyncio.gather(*tasks)


# [단독 실행 테스트] 이 파일만 실행할 때 동작 확인
if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("대화를 종료합니다.")
