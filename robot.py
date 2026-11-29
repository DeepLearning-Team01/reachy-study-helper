from reachy_mini import ReachyMini

_robot = None  # 연결 담아 두는 곳 (처음엔 비어 있음)


def get_robot(): # 로봇(시뮬레이터)에 한 번만 연결하고, 다음부터는 같은 연결을 돌려줌.
    global _robot
    if _robot is None:
        _robot = ReachyMini(connection_mode="localhost_only")  # 내 컴퓨터(localhost:8000)의 시뮬레이터에 연결
    return _robot