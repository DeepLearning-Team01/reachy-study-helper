import base64
import cv2
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
import time

# 1. WSL2에 실행 중인 Ollama(gemma4:e4b) 연결
llm = ChatOllama(
    model="gemma4:e4b",
    base_url="http://127.0.0.1:11434",
    temperature=0.2,  # 사물 식별 정확도를 위해 낮은 온도 권장
)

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

# 3. 이미지와 사용자 질문을 함께 Ollama에 전달하여 분석
def analyze_object_in_view(user_question: str) -> str:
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

    response = llm.invoke(messages)
    return response.content.strip()

if __name__ == "__main__":
    # 실제 파이프라인에서는 STT로 변환된 텍스트가 user_query로 들어옴
    user_query = "지금 내 앞에 있는 물건이 뭔지 맞춰봐."
    print(f"👤 요청: {user_query}")

    answer = analyze_object_in_view(user_query)
    print(f"🤖 리치미니: {answer}")