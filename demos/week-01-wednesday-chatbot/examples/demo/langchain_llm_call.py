"""LangChain으로 Claude를 호출하는 가장 간단한 예제입니다.

흐름: 프롬프트 템플릿 → 모델 → 문자열 출력 파서
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_anthropic import ChatAnthropic

from examples.sdk_chat import API_URL, MODEL, ChatError, read_api_key


# 1) 프롬프트: {topic} 자리에 질문 주제를 넣어요.
prompt = ChatPromptTemplate.from_messages([
    ("system", "쉬운 한국어로 두 문장 이내로 답하세요."),
    ("human", "{topic}에 대해 초보자에게 설명해 주세요."),
])

# 2) 모델: 키는 .env에서 읽어요. 키 값은 출력하지 않아요.
try:
    model = ChatAnthropic(
        model=MODEL,
        api_key=read_api_key(),
        base_url=API_URL,
        max_tokens=300,
        max_retries=0,
        timeout=30,
    )
except ChatError as error:
    sys.exit(str(error))

# 3) 체인: prompt | model | parser 를 | 로 연결해요.
chain = prompt | model | StrOutputParser()

topic = sys.argv[1] if len(sys.argv) > 1 else "가상환경"

try:
    answer = chain.invoke({"topic": topic})
except Exception as error:  # 네트워크·인증 오류를 한 줄로 보여 줘요.
    sys.exit(f"호출에 실패했어요: {type(error).__name__}")

print(f"주제: {topic}")
print(f"모델: {MODEL}")
print("\n답변")
print(answer)
