"""LLM 답변을 내가 정한 데이터 형식(Pydantic)에 맞춰 받는 예제입니다.

흐름: 프롬프트 → 모델(with_structured_output) → Pydantic 객체 → 카테고리별 출력
LLM이 자유 글로 답하지 않고, 정해 둔 필드와 카테고리 값만 돌려주도록 강제합니다.
"""

import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from examples.sdk_chat import API_URL, MODEL, ChatError, read_api_key


# 1) 내가 원하는 데이터 형식: 카테고리는 세 가지 값 중 하나만 허용돼요.
Mood = Literal["따뜻함", "상쾌", "차분함"]
MOODS = ("따뜻함", "상쾌", "차분함")


class Song(BaseModel):
    category: Mood = Field(description="이 곡이 속한 분위기 카테고리")
    title: str = Field(description="곡 제목")
    artist: str = Field(description="아티스트 이름")
    reason: str = Field(description="이 카테고리에 넣은 이유, 한 문장")


class MusicPlaylist(BaseModel):
    theme: str = Field(description="오늘의 음악 주제 한 줄")
    songs: list[Song] = Field(
        description="카테고리마다 한 곡씩, 따뜻함·상쾌·차분함 순서로 정확히 3곡",
        min_length=3,
        max_length=3,
    )


# 2) 프롬프트: 주제를 넣고 형식 규칙을 적어요.
prompt = ChatPromptTemplate.from_messages([
    ("system", "당신은 음악 큐레이터입니다. 요청받은 주제에 맞춰 카테고리마다 곡을 한 곡씩 고르세요. "
               "카테고리는 반드시 '따뜻함', '상쾌', '차분함' 중 하나여야 합니다."),
    ("human", "{topic}"),
])


def build_model():
    try:
        base = ChatAnthropic(
            model=MODEL,
            api_key=read_api_key(),
            base_url=API_URL,
            max_tokens=800,
            max_retries=0,
            timeout=30,
        )
    except ChatError as error:
        sys.exit(str(error))
    # 응답을 MusicPlaylist 형식으로 받도록 고정해요.
    return base.with_structured_output(MusicPlaylist)


def print_playlist(playlist: MusicPlaylist):
    print(f"주제: {playlist.theme}\n")
    for mood in ("따뜻함", "상쾌", "차분함"):
        for song in playlist.songs:
            if song.category == mood:
                print(f"[{mood}] {song.title} - {song.artist}")
                print(f"  이유: {song.reason}")
        print()


if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]) or "오늘 음악 추천"
    chain = prompt | build_model()
    try:
        playlist = chain.invoke({"topic": topic})
    except Exception as error:  # 네트워크·인증 오류를 한 줄로 보여 줘요.
        sys.exit(f"호출에 실패했어요: {type(error).__name__}")
    print_playlist(playlist)
