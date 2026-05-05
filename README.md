# 📅 CrewAI Schedule - 멀티 에이전트 일정 관리

**CrewAI + RAG + FastAPI 기반 대화형 일정 관리 웹앱**

> LangGraph 버전(schedule-ai)과 동일한 기능을
> CrewAI 멀티 에이전트로 재구현한 비교 포트폴리오

-----

## 🎯 프로젝트 개요

자연어로 일정을 추가·조회·삭제·검색·추천하는 AI 일정 관리 웹앱입니다.
LangGraph 버전과 동일한 구조를 CrewAI로 재구현하여
두 프레임워크의 설계 철학과 차이점을 직접 비교했습니다.

-----

## 🛠 기술 스택

|분류      |기술                                  |
|--------|------------------------------------|
|멀티 에이전트 |CrewAI 1.9.3                        |
|LLM     |OpenAI GPT-4o-mini (직접 API 호출)      |
|RAG     |FAISS VectorStore, OpenAI Embeddings|
|임베딩/벡터DB|LangChain Community (RAG 전용)        |
|백엔드     |FastAPI, Uvicorn                    |
|프론트엔드   |HTML, CSS, JavaScript               |
|저장소     |JSON 파일, FAISS 인덱스                  |
|환경      |Python 3.12, venv                   |

-----

## 🏗 시스템 아키텍처

```
사용자 입력 (브라우저)
        ↓
FastAPI POST /chat
        ↓
Supervisor (의도 분석) ← OpenAI API 직접 호출
        ↓ 라우팅
┌─────────────────────────────────────┐
│  관리 Agent   추가 / 조회 / 삭제    │
│  검색 Agent   RAG 유사도 검색       │
│  추천 Agent   빈 시간 분석 + 추천   │
└─────────────────────────────────────┘
        ↓
Tool 실행 → JSON 저장 + FAISS 인덱스 갱신
        ↓
JSONResponse → 브라우저 렌더링
```

-----

## 🔄 LangGraph vs CrewAI 비교

|항목      |LangGraph (schedule-ai)               |CrewAI (this)               |
|--------|--------------------------------------|----------------------------|
|Agent 정의|create_react_agent(llm, tools, prompt)|Agent(role, goal, backstory)|
|흐름 제어   |StateGraph 노드/엣지 명시                   |Task + Process 위임           |
|조건 분기   |add_conditional_edges()               |Supervisor가 직접 판단           |
|흐름 가시성  |코드 = 다이어그램                            |내부 실행 추상화                   |
|프로토타입   |복잡하지만 명확                              |빠르고 직관적                     |

-----

## ✨ 주요 기능

### 1. 멀티 에이전트 구조 (CrewAI)

```
관리 Agent   → role: "일정 관리 전문가"
               goal: "정확하게 추가, 조회, 삭제"
               tools: [add, get, delete]

검색 Agent   → role: "일정 검색 전문가"
               goal: "의미 기반으로 관련 일정 탐색"
               tools: [search, get]

추천 Agent   → role: "일정 추천 전문가"
               goal: "빈 시간 분석 후 최적 시간 제안"
               tools: [recommend, get]
```

### 2. RAG 기반 유사도 검색

```
"병원 관련 일정 있어?" → "치과 예약" 도 찾아냄
키워드 불일치도 의미 기반으로 검색 가능
```

### 3. 자연어 날짜 파싱

```
입력: "다음주 금요일 오후 2시 골프"
저장: "2026/05/15 금요일 오후 2시 골프"

Python이 날짜 직접 계산 → LLM에 정확한 날짜표 주입
LLM은 의도 파악만 담당 (하네스 엔지니어링)
```

### 4. 역할 분담 설계

```
CrewAI     → Agent 오케스트레이션
LangChain  → RAG 유틸리티 (벡터 검색)
OpenAI API → LLM 직접 호출 (버전 충돌 우회)
```

-----

## 📁 프로젝트 구조

```
crewai-schedule/
├── crewai_app.py        # FastAPI 웹앱 (최종)
├── crewai_schedule.py   # 터미널 버전
├── templates/
│   └── index.html       # 채팅 UI
├── static/
│   └── style.css        # 스타일
├── schedules.json       # 일정 데이터
├── schedules_faiss/     # FAISS 벡터 인덱스
├── .env                 # API 키 (gitignore)
├── .gitignore
└── requirements.txt
```

-----

## 🚀 실행 방법

### 1. 환경 설정

```bash
git clone https://github.com/yahokim2/crewai-schedule
cd crewai-schedule
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. API 키 설정

```bash
# .env 파일 생성
OPENAI_API_KEY=sk-your-api-key-here
CREWAI_TRACING_ENABLED=false
```

### 3. 서버 실행

```bash
uvicorn crewai_app:app --reload
```

### 4. 브라우저 접속

```
http://localhost:8000
```

-----

## 💬 사용 예시

```
"다음주 금요일 오후 2시 팀 미팅 추가해줘"
"전체 일정 알려줘"
"치과 관련 일정 있어?"
"1번 일정 삭제해줘"
"이번 주 운동할 시간 추천해줘"
```

-----

## 🔍 핵심 설계 포인트

**1. CrewAI Role/Goal/Backstory 페르소나 설계**

> LangGraph의 시스템 프롬프트 방식 대신
> Role·Goal·Backstory로 Agent 정체성을 부여
> LLM이 역할을 더 명확히 인식

**2. 의존성 충돌 해결 경험**

> CrewAI(openai 1.83.0 요구) + langchain-openai(openai 2.x 요구)
> 버전 충돌 직접 경험 → langchain-openai 제거
> OpenAI API 직접 호출 방식으로 전환

**3. 하네스 엔지니어링 적용**

> Python이 날짜 계산, LLM은 의도 파악만
> “LLM이 실수할 수 없는 환경 설계”

**4. 동일 기능 두 프레임워크 비교 구현**

> LangGraph: 흐름이 코드에 명시적 → 다이어그램화 유리
> CrewAI: 역할 중심 설계 → 빠른 프로토타입 유리

-----

## 🔗 관련 프로젝트

**LangGraph 버전**: [schedule-ai](https://github.com/yahokim2/schedule_ai)

> 동일한 기능을 LangGraph StateGraph로 구현한 버전

-----

## 📦 주요 패키지

```
crewai==1.9.3
openai==1.83.0
langchain-community
faiss-cpu
fastapi
uvicorn
```