# ============================================================
# crewai_app.py — CrewAI 멀티 에이전트 일정 관리 웹앱
# ============================================================
# FastAPI 기반 웹 애플리케이션
# 기존 터미널 버전을 웹으로 변환
# ============================================================

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from dotenv import load_dotenv
import os
import json
from datetime import datetime, timedelta
import openai
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ── FastAPI 앱 생성 ───────────────────────────────────────
app = FastAPI(title="CrewAI 일정 관리", description="AI 기반 일정 관리 웹앱")

# ── StaticFiles, Jinja2Templates 설정 ──────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# ── 대화 이력 관리 ────────────────────────────────────────
history = []

# ── LLM 설정 ─────────────────────────────────────────────
llm = LLM(
    model="gpt-4o-mini",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY")
)

# ── 파일 경로 ────────────────────────────────────────────
SCHEDULE_FILE = "schedules.json"
FAISS_INDEX   = "schedules_faiss"

# ── JSON 저장/불러오기 ───────────────────────────────────
def load_schedules() -> list:
    if os.path.exists(SCHEDULE_FILE):
        with open(SCHEDULE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def save_schedules(schedules: list):
    with open(SCHEDULE_FILE, "w", encoding="utf-8") as f:
        json.dump(schedules, f, ensure_ascii=False, indent=2)

# ── 임베딩 + FAISS ──────────────────────────────────────
embeddings = OpenAIEmbeddings(
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

def rebuild_faiss():
    schedules = load_schedules()
    if schedules:
        texts = [s["content"] for s in schedules]
        vs = FAISS.from_texts(texts, embeddings)
        vs.save_local(FAISS_INDEX)

def search_faiss(query: str, k: int = 3) -> list:
    if not os.path.exists(FAISS_INDEX):
        return []
    vs = FAISS.load_local(
        FAISS_INDEX, embeddings,
        allow_dangerous_deserialization=True
    )
    results = vs.similarity_search(query, k=k)
    return [r.page_content for r in results]

# ── 날짜 파싱 ────────────────────────────────────────────
def parse_date_with_llm(content: str) -> str:
    today = datetime.now()
    weekday_kor = ["월", "화", "수", "목", "금", "토", "일"]
    this_monday = today - timedelta(days=today.weekday())

    date_table = {}
    for i in range(7):
        d = this_monday + timedelta(days=i)
        # 이번주 키 이름 → "이번주 월요일" 형태로
        date_table[f"이번주 {weekday_kor[i]}요일"] = \
            d.strftime(f"%Y/%m/%d {weekday_kor[i]}요일")
        # 다음주 키 이름 → "다음주 금요일" 형태로
        d2 = this_monday + timedelta(days=7+i)
        date_table[f"다음주 {weekday_kor[i]}요일"] = \
            d2.strftime(f"%Y/%m/%d {weekday_kor[i]}요일")

    date_table["오늘"] = today.strftime(
        f"%Y/%m/%d {weekday_kor[today.weekday()]}요일")
    date_table["내일"] = (today + timedelta(days=1)).strftime(
        f"%Y/%m/%d {weekday_kor[(today.weekday()+1)%7]}요일")
    date_table["모레"] = (today + timedelta(days=2)).strftime(
        f"%Y/%m/%d {weekday_kor[(today.weekday()+2)%7]}요일")

    table_str = "\n".join([f"{k} = {v}" for k, v in date_table.items()])
    print ("=== 임시 확인용 ===") # 임시 확인용
    print (table_str) # 임시 확인용

    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": f"""아래 날짜표를 보고 일정 내용의 날짜를 변환하세요.
절대 직접 계산하지 말고 반드시 아래 표에서 찾아서 그대로 사용하세요.

=== 날짜표 ===
{table_str}

변환 규칙:
1. 날짜를 YYYY/MM/DD 요일 형식으로 맨 앞에 추가
2. 시간 앞에 오전/오후 반드시 표시
3. 원본의 날짜/요일/시간 표현은 반드시 제거
4. 시간 표현 뒤에 반드시 공백을 넣으세요
   예) 오전 11시 당산동 → "오전 11시 당산동" (공백 유지)
5. 변환된 결과만 출력. 설명 없이."""},
            {"role": "user", "content": content}
        ]
    )
    return response.choices[0].message.content.strip()

# ============================================================
# CrewAI Tool 정의
# ============================================================
# LangChain @tool 과 동일한 개념
# CrewAI의 @tool 데코레이터 사용
# docstring → Agent가 읽는 Tool 설명서 (동일)

@tool("add_schedule")
def add_schedule(content: str) -> str:
    """사용자의 일정을 추가합니다.
    사용 예: '내일 오후 2시 미팅 추가해줘'
    반드시 1번만 호출하세요."""
    parsed_content = parse_date_with_llm(content)
    schedules = load_schedules()

    existing = [s["content"] for s in schedules]
    if parsed_content in existing:
        return f"⚠️ '{parsed_content}' 일정이 이미 존재합니다."

    schedules.append({
        "content": parsed_content,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
    })
    save_schedules(schedules)
    rebuild_faiss()
    return f"✅ '{parsed_content}' 일정을 저장했습니다."

@tool("get_schedules")
def get_schedules(dummy: str = "") -> str:
    """저장된 전체 일정 목록을 보여줍니다.
    사용 예: '전체 일정 알려줘', '일정 목록 보여줘'"""
    schedules = load_schedules()
    if not schedules:
        return "저장된 일정이 없습니다."
    result = "📅 전체 일정:\n"
    for i, s in enumerate(schedules, 1):
        result += f"{i}. {s['content']} ({s['created_at']})\n"
    return result

@tool("delete_schedule")
def delete_schedule(index: int) -> str:
    """번호로 일정을 삭제합니다. 반드시 하나씩만 삭제합니다.
    사용 예: '1번 삭제해줘' → index=1"""
    schedules = load_schedules()
    if not schedules:
        return "삭제할 일정이 없습니다."
    if index < 1 or index > len(schedules):
        return f"1~{len(schedules)} 사이의 번호를 입력해주세요."
    deleted = schedules.pop(index - 1)
    save_schedules(schedules)
    rebuild_faiss()
    return f"🗑️ '{deleted['content']}' 삭제했습니다."

@tool("search_schedule")
def search_schedule(query: str) -> str:
    """키워드로 관련 일정을 벡터 검색합니다.
    사용 예: '병원 관련 일정 있어?', '회의 일정 찾아줘'"""
    results = search_faiss(query, k=3)
    if not results:
        return "관련 일정을 찾을 수 없습니다."
    result = f"🔍 '{query}' 관련 일정:\n"
    for i, r in enumerate(results, 1):
        result += f"{i}. {r}\n"
    return result

@tool("recommend_schedule")
def recommend_schedule(request: str) -> str:
    """빈 시간을 분석해서 일정을 추천합니다."""
    schedules = load_schedules()
    today = datetime.now()
    weekday_kor = ["월", "화", "수", "목", "금", "토", "일"]
    today_str = today.strftime("%Y/%m/%d")
    today_weekday = weekday_kor[today.weekday()]

    schedule_list = "\n".join(
        [f"- {s['content']}" for s in schedules]
    ) if schedules else "저장된 일정 없음"

    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": f"""오늘은 {today_str} ({today_weekday}요일)입니다.
현재 저장된 일정:
{schedule_list}
위 일정을 참고해서 빈 시간을 추천해주세요.
구체적인 날짜와 시간 2~3개 옵션 제시."""},
            {"role": "user", "content": request}
        ]
    )
    return f"💡 일정 추천:\n{response.choices[0].message.content}"

# ============================================================
# CrewAI Agent 정의
# ============================================================
# LangGraph 버전과 핵심 차이:
# LangGraph  → create_react_agent(llm, tools, prompt)
# CrewAI     → Agent(role, goal, backstory, tools, llm)
#
# CrewAI Agent는 role/goal/backstory 로 페르소나 부여
# → LLM이 역할을 더 명확히 이해

# 관리 Agent
manager_agent = Agent(
    role="일정 관리 전문가",
    goal="사용자의 일정을 정확하게 추가, 조회, 삭제한다",
    backstory="""당신은 10년 경력의 일정 관리 전문가입니다.
사용자의 일정을 빠짐없이 정확하게 관리합니다.
반드시 Tool을 호출해서 작업하며 중복 저장을 절대 하지 않습니다.""",
    tools=[add_schedule, get_schedules, delete_schedule],
    llm=llm,
    verbose=True
)

# 검색 Agent
searcher_agent = Agent(
    role="일정 검색 전문가",
    goal="키워드와 의미 기반으로 관련 일정을 정확히 찾아낸다",
    backstory="""당신은 정보 검색 전문가입니다.
키워드가 정확히 일치하지 않아도 의미가 비슷한 일정을 찾아냅니다.
반드시 search_schedule Tool을 사용해서 검색합니다.""",
    tools=[search_schedule, get_schedules],
    llm=llm,
    verbose=True
)

# 추천 Agent
recommender_agent = Agent(
    role="일정 추천 전문가",
    goal="현재 일정을 분석해서 최적의 빈 시간을 추천한다",
    backstory="""당신은 시간 관리 컨설턴트입니다.
기존 일정과 겹치지 않는 최적의 시간을 찾아 추천합니다.
구체적인 날짜와 시간을 2~3개 옵션으로 제안합니다.""",
    tools=[recommend_schedule, get_schedules],
    llm=llm,
    verbose=True
)

# ============================================================
# CrewAI Task + Crew 실행 함수
# ============================================================
# LangGraph 버전과 핵심 차이:
# LangGraph  → StateGraph.compile() → multi_agent.invoke()
# CrewAI     → Task 정의 → Crew 구성 → crew.kickoff()

def run_crew(user_input: str) -> str:
    """사용자 입력에 따라 적합한 Agent + Task 실행"""

    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": """사용자 입력을 분석해서 아래 중 하나만 출력하세요.
manage   : 일정 추가, 조회, 삭제
search   : 키워드로 일정 검색
recommend: 빈 시간 분석, 일정 추천
반드시 manage / search / recommend 중 하나만 출력."""},
            {"role": "user", "content": user_input}
        ]
    )
    intent = response.choices[0].message.content.strip().lower()

    if intent not in ["manage", "search", "recommend"]:
        intent = "manage"

    # 의도에 따라 Agent + Task 선택
    if intent == "manage":
        task = Task(
            description=f"다음 일정 관련 요청을 처리하세요: {user_input}",
            expected_output="처리 결과를 한국어로 친절하게 답변",
            agent=manager_agent
        )
    elif intent == "search":
        task = Task(
            description=f"다음 검색 요청을 처리하세요: {user_input}",
            expected_output="검색된 일정 목록을 한국어로 답변",
            agent=searcher_agent
        )
    else:
        task = Task(
            description=f"다음 추천 요청을 처리하세요: {user_input}",
            expected_output="추천 일정을 구체적인 날짜와 시간으로 답변",
            agent=recommender_agent
        )

    # Crew 구성 및 실행
    # Process.sequential: 순차 실행 (Task 하나씩)
    crew = Crew(
        agents=[manager_agent, searcher_agent, recommender_agent],
        tasks=[task],
        process=Process.sequential,
        verbose=True
    )

    result = crew.kickoff()
    return str(result)

# ============================================================
# FastAPI 엔드포인트
# ============================================================

@app.get("/")
async def home(request: Request):
    """메인 페이지 반환"""
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/chat")
async def chat(request: Request):
    """채팅 엔드포인트 - CrewAI 실행"""
    data = await request.json()
    user_message = data.get("message", "").strip()
    if not user_message:
        return JSONResponse(content={"reply": "메시지를 입력해주세요."}, status_code=400)

    # 대화 이력에 추가
    history.append({"role": "user", "message": user_message})

    # CrewAI 실행
    reply = run_crew(user_message)

    # 대화 이력에 추가
    history.append({"role": "ai", "message": reply})

    return JSONResponse(content={"reply": reply})

@app.get("/schedules")
async def get_schedules_endpoint():
    """사이드바용 일정 목록 반환"""
    schedules = load_schedules()
    return JSONResponse(content={"schedules": schedules})

# ============================================================
# 앱 실행
# ============================================================
rebuild_faiss()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)