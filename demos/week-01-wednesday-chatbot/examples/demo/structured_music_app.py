"""structured_music.py의 음악 추천을 Streamlit 화면으로 보여 주는 예제입니다.

실행: ./.venv/bin/python -m streamlit run examples/demo/structured_music_app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from examples.demo.structured_music import MOODS, build_model, prompt
from examples.sdk_chat import ChatError, read_api_key


MOOD_STYLE = {
    "따뜻함": "🟧",
    "상쾌": "🟦",
    "차분함": "🟩",
}


st.set_page_config(page_title="분위기별 음악 추천")
st.title("분위기별 음악 추천")
st.caption("LangChain이 Claude 응답을 따뜻함 · 상쾌 · 차분함 카테고리 형식으로 받아 화면에 보여 줍니다.")

with st.sidebar:
    st.caption("입력한 주제는 Claude API에 전송됩니다. API 비용이 들 수 있어요.")
    st.caption("API 키는 실습 폴더의 `.env` 또는 환경 변수에서 읽어요.")

topic = st.text_input("어떤 음악을 찾나요?", value="오늘 음악 추천", placeholder="예: 비 오는 날 카페에서 듣기 좋은 노래")
go = st.button("추천 받기", type="primary", disabled=not topic.strip())

if go:
    # 키가 없으면 build_model()이 프로그램을 끝내므로 먼저 확인해요.
    try:
        read_api_key()
    except ChatError as error:
        st.error(str(error))
        st.stop()

    chain = prompt | build_model()
    try:
        with st.spinner("Claude가 곡을 고르는 중..."):
            playlist = chain.invoke({"topic": topic.strip()})
    except Exception as error:  # 네트워크·인증·검증 오류를 한 줄로 알려 줘요.
        st.error(f"추천을 받지 못했어요: {type(error).__name__}")
        st.stop()

    st.subheader(playlist.theme)
    columns = st.columns(len(MOODS))
    for column, mood in zip(columns, MOODS):
        with column:
            st.markdown(f"### {MOOD_STYLE.get(mood, '')} {mood}")
            for song in playlist.songs:
                if song.category == mood:
                    with st.container(border=True):
                        st.markdown(f"**{song.title}**")
                        st.caption(song.artist)
                        st.write(song.reason)
