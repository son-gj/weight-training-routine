import os
import json
from typing import List
import streamlit as st
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# 1. Pydantic 데이터 스키마 정의
class UserSummary(BaseModel):
    primary_goal: str = Field(description="운동 목표 요약")
    training_split: str = Field(description="추천 분할 방식 (예: 2분할, 무분할 등)")
    frequency_per_week: int = Field(description="주당 운동 횟수")
    duration_per_session_min: int = Field(description="세션당 소요 시간(분)")
    safety_considerations: List[str] = Field(description="부상 방지 및 제약사항 리스트")

class WarmUpItem(BaseModel):
    name: str = Field(description="준비운동 종목명")
    duration_or_reps: str = Field(description="시간 또는 반복수")
    guideline: str = Field(description="수행 팁")

class MainWorkoutItem(BaseModel):
    order: int = Field(description="순서")
    exercise_name: str = Field(description="운동 이름")
    target_part: str = Field(description="자극 부위")
    sets: int = Field(description="세트 수")
    reps: str = Field(description="반복 횟수 또는 시간")
    rest_seconds: int = Field(description="세트 간 휴식(초)")
    rpe: str = Field(description="운동 강도 (RPE)")
    key_points: str = Field(description="자세 핵심 큐 및 부상 방지 팁")
    alternative_if_difficult: str = Field(description="어려울 때 대체 운동")

class CoolDownItem(BaseModel):
    name: str = Field(description="정리운동 종목명")
    duration_or_reps: str = Field(description="시간 또는 반복수")
    guideline: str = Field(description="수행 팁")

class DayWorkoutPlan(BaseModel):
    day_number: int = Field(description="루틴 번호")
    day_name: str = Field(description="세션 명칭 (예: Day 1 - 상체 푸시)")
    target_muscle_groups: List[str] = Field(description="타깃 부위")
    estimated_duration_min: int = Field(description="예상 소요 시간(분)")
    warm_up: List[WarmUpItem] = Field(description="준비운동")
    main_workout: List[MainWorkoutItem] = Field(description="본운동")
    cool_down: List[CoolDownItem] = Field(description="정리운동")

class CoachAdvice(BaseModel):
    nutrition_tip: str = Field(description="영양/식단 팁")
    progressive_overload_guide: str = Field(description="점진적 과부하/증량 가이드")
    general_warning: str = Field(description="주의사항")

class WorkoutRoutineResponse(BaseModel):
    user_summary: UserSummary
    weekly_schedule: List[DayWorkoutPlan]
    coach_advice: CoachAdvice


# 2. 무료 Gemini API 호출 엔진
def generate_routine_gemini(user_input: str, api_key: str) -> WorkoutRoutineResponse:
    client = genai.Client(api_key=api_key)
    
    # 1. 다양성과 창의성을 유도하는 프롬프트 추가
    system_prompt = """
    당신은 15년 경력의 전문 운동 생리학자이자 맞춤형 피트니스 코치입니다.
    사용자의 요구사항을 분석하여 과학적이고 안전한 맞춤형 운동 루틴을 생성하십시오.

    [핵심 원칙]
    1. 안전 최우선: 부상/통증 부위는 충격을 주는 운동을 완전 배제하고 안전한 대체 운동으로 구성할 것.
    2. 다양성과 흥미: 항상 같은 뻔한 정석 운동만 고집하지 말고, 다양한 보조 운동, 앵글 변형, 슈퍼세트 또는 기능성 트레이닝 요소를 적절히 조합하여 매번 신선한 루틴을 제시할 것.
    3. 구조화: 각 세션은 반드시 Warm-up -> Main Workout -> Cool-down의 3단계 구조를 가질 것.
    4. 실현 가능성: 사용자가 명시한 환경(홈트/헬스장) 및 가용 기구 범위 내의 운동만 선정할 것.
    """

    # 2. temperature를 0.7~0.9 수준으로 지정하여 다양성 확보
    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=user_input,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.85,  # <-- 창의성/다양성 수치 추가 (기본값보다 다채로운 종목 선택)
            response_mime_type="application/json",
            response_schema=WorkoutRoutineResponse,
        ),
    )
    
    return WorkoutRoutineResponse.model_validate_json(response.text)


# 3. Streamlit 웹 화면
st.set_page_config(page_title="AI 맞춤형 운동 루틴 플래너", page_icon="🏋️", layout="wide")

st.title("🏋️ AI 맞춤형 운동 루틴 플래너")
st.caption("Google Gemini 무료 API를 활용해 개인 맞춤형 운동 루틴을 생성합니다.")

with st.sidebar:
    st.header("⚙️ 환경 설정")
    api_key_input = st.text_input(
        "Gemini API Key (무료)", 
        type="password", 
        value=os.environ.get("GEMINI_API_KEY", ""),
        help="Google AI Studio에서 발급받은 키를 입력하세요."
    )
    st.markdown("---")
    st.markdown("### 💡 입력 예시 템플릿")
    if st.button("예시 1: 홈트 + 무릎 통증"):
        st.session_state["prompt_input"] = "무릎이 좀 안 좋아서 스쿼트나 런지는 피하고 싶어. 집에서 3kg 덤벨 2개로 주 3회, 하루 30분씩 상체랑 뱃살 위주로 탄력 붙이고 싶어. 운동 초보야."
    if st.button("예시 2: 헬스장 + 벌크업"):
        st.session_state["prompt_input"] = "헬스장 다닌 지 6개월 된 남성입니다. 주 4회, 회당 60분씩 가슴과 등을 키우는 상하체 2분할 루틴을 짜줘. 허리 디스크는 없음."

if "prompt_input" not in st.session_state:
    st.session_state["prompt_input"] = ""

user_text = st.text_area(
    "운동 목표 및 현재 상황을 자유롭게 입력해 주세요:",
    value=st.session_state["prompt_input"],
    height=120,
    placeholder="예: 허리 디스크가 약간 있어서 데드리프트는 피하고 싶어요. 홈트로 덤벨 5kg 두 개 있고, 주 3회 40분씩 어깨와 등 위주로 넓히고 싶습니다."
)
# 운동 스타일 및 성향 선택 옵션
col_opt1, col_opt2 = st.columns(2)
with col_opt1:
    style_option = st.selectbox(
        "선호하는 운동 스타일",
        [
            "균형잡힌 표준 루틴",
            "고립 위주 자극 중심 (보디빌딩)",
            "칼로리 소모 극대화 (서킷/인터벌)",
            "스트렝스 & 파워 중심",
            "맨몸/기능성 트레이닝"
        ]
    )
with col_opt2:
    variety_option = st.radio(
        "루틴 성향",
        ["대표 메인 운동 위주", "색다른 변형/보조 운동 포함"],
        horizontal=True
    )

generate_btn = st.button("🚀 맞춤 루틴 생성하기 (무료)", type="primary", use_container_width=True)

# 4. 결과 출력
if generate_btn:
    if not api_key_input:
        st.error("⚠️ 사이드바에 발급받은 Gemini API Key를 입력해 주세요.")
    elif not user_text.strip():
        st.warning("⚠️ 운동 목표나 상황을 입력해 주세요.")
    else:
        with st.spinner("AI 코치가 안전하고 최적화된 루틴을 설계 중입니다..."):
            try:
                result = generate_routine_gemini(user_text, api_key_input)
                
                st.success("✅ 맞춤 루틴이 생성되었습니다!")
                
                col1, col2, col3 = st.columns(3)

                with col1:
                    with st.container(border=True):
                        st.caption("🎯 운동 목표")
                        st.markdown(
                            f"<div style='font-size: 15px; font-weight: 600; line-height: 1.4;'>{result.user_summary.primary_goal}</div>", 
                            unsafe_allow_html=True
                        )

                with col2:
                    with st.container(border=True):
                        st.caption("🔄 추천 분할")
                        st.markdown(
                            f"<div style='font-size: 15px; font-weight: 600; line-height: 1.4;'>{result.user_summary.training_split}</div>", 
                            unsafe_allow_html=True
                        )

                with col3:
                    with st.container(border=True):
                        st.caption("⏱️ 주당 빈도 / 시간")
                        st.markdown(
                            f"<div style='font-size: 15px; font-weight: 600; line-height: 1.4;'>주 {result.user_summary.frequency_per_week}회 / {result.user_summary.duration_per_session_min}분</div>", 
                            unsafe_allow_html=True
                        )
                
                if result.user_summary.safety_considerations:
                    st.info("🛡️ **반영된 안전 고려사항:**\n- " + "\n- ".join(result.user_summary.safety_considerations))
                
                st.markdown("---")
                st.subheader("📅 주간 세션별 운동 플랜")

                tabs = st.tabs([f"Day {day.day_number}" for day in result.weekly_schedule])
                
                for idx, day in enumerate(result.weekly_schedule):
                    with tabs[idx]:
                        st.markdown(f"### {day.day_name} `(예상 소요: {day.estimated_duration_min}분)`")
                        st.caption(f"타깃 부위: {', '.join(day.target_muscle_groups)}")
                        
                        with st.expander("🔥 1단계: 웜업 (Warm-up)", expanded=False):
                            for w in day.warm_up:
                                st.write(f"- **{w.name}** ({w.duration_or_reps}): {w.guideline}")
                        
                        st.markdown("#### 💪 2단계: 본운동 (Main Workout)")
                        table_data = []
                        for m in day.main_workout:
                            table_data.append({
                                "순서": m.order,
                                "운동명": m.exercise_name,
                                "타깃": m.target_part,
                                "세트 x 횟수": f"{m.sets}세트 x {m.reps}",
                                "휴식": f"{m.rest_seconds}초",
                                "강도": m.rpe,
                                "핵심 팁": m.key_points,
                                "대체 운동": m.alternative_if_difficult
                            })
                        st.dataframe(table_data, use_container_width=True, hide_index=True)
                        
                        with st.expander("🧘 3단계: 쿨다운 (Cool-down)", expanded=False):
                            for c in day.cool_down:
                                st.write(f"- **{c.name}** ({c.duration_or_reps}): {c.guideline}")

                st.markdown("---")
                st.subheader("📋 전문 코치 조언")
                c_col1, c_col2 = st.columns(2)
                with c_col1:
                    st.markdown(f"🥗 **식단 조언:**\n\n{result.coach_advice.nutrition_tip}")
                with c_col2:
                    st.markdown(f"📈 **점진적 과부하 가이드:**\n\n{result.coach_advice.progressive_overload_guide}")
                
                st.warning(f"⚠️ **주의사항:** {result.coach_advice.general_warning}")

            except Exception as e:
                st.error(f"오류가 발생했습니다: {str(e)}")
