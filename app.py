import os
import json
from typing import List, Optional
import streamlit as st
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# ----------------------------------------------------
# 1. 숙련도 적응형 Pydantic 스키마 정의
# ----------------------------------------------------
class UserSummary(BaseModel):
    experience_level_label: str = Field(description="판정된 사용자 숙련도 (초보자 / 중급자 / 고급자)")
    primary_goal: str = Field(description="운동 목표 요약")
    training_split: str = Field(description="추천 분할 방식")
    frequency_per_week: int = Field(description="주당 운동 횟수")
    duration_per_session_min: int = Field(description="세션당 소요 시간(분)")
    level_specific_strategy: str = Field(description="해당 숙련도에 맞춘 이번 루틴의 핵심 설계 전략")
    safety_considerations: List[str] = Field(description="부상 방지 및 제약사항 목록")

class WarmUpItem(BaseModel):
    name: str = Field(description="준비운동 종목명")
    duration_or_reps: str = Field(description="시간 또는 반복수")
    guideline: str = Field(description="초보자는 쉬운 설명, 상급자는 가동성/활성화 중심 팁")

class MainWorkoutItem(BaseModel):
    order: int = Field(description="운동 순서")
    exercise_name: str = Field(description="운동 명칭 (초보자는 쉬운 우리말 병기)")
    target_part: str = Field(description="자극 부위")
    sets: int = Field(description="세트 수")
    reps: str = Field(description="반복 횟수 또는 시간")
    rest_seconds: int = Field(description="휴식 시간(초)")
    
    # 초보자 친화적 가이드
    easy_form_guide: str = Field(description="[초보자용] 직관적인 동작 방법 및 쉬운 비유")
    breathing_tip: str = Field(description="[초보자용] 정확한 들숨/날숨 타이밍")
    why_this_exercise: str = Field(description="[초보자용] 이 운동을 하는 이유와 자극 느끼는 법")
    
    # 중/고급자용 전문 데이터 (초보자일 경우 null 또는 빈문자열 가능)
    target_rir_or_rpe: Optional[str] = Field(None, description="[중/고급자용] 목표 RIR(여유 횟수) 또는 RPE 강도")
    tempo: Optional[str] = Field(None, description="[중/고급자용] 수행 템포 (예: 3-0-1-0)")
    warmup_sets_protocol: Optional[str] = Field(None, description="[중/고급자용] 본세트 진입 전 웜업세트 구성법")
    biomechanic_cue: Optional[str] = Field(None, description="[중/고급자용] 해부학적/역학적 디테일 큐 (관절 각도, 토크 등)")
    
    alternative_exercise: str = Field(description="기구가 없거나 어려울 때의 대체 운동")

class CoolDownItem(BaseModel):
    name: str = Field(description="정리운동 종목명")
    duration_or_reps: str = Field(description="시간 또는 반복수")
    guideline: str = Field(description="수행 가이드")

class DayWorkoutPlan(BaseModel):
    day_number: int = Field(description="루틴 번호")
    day_name: str = Field(description="세션 명칭")
    target_muscle_groups: List[str] = Field(description="타깃 부위")
    estimated_duration_min: int = Field(description="예상 소요 시간(분)")
    warm_up: List[WarmUpItem] = Field(description="준비운동")
    main_workout: List[MainWorkoutItem] = Field(description="본운동")
    cool_down: List[CoolDownItem] = Field(description="정리운동")

class WeeklyVolumeSummary(BaseModel):
    muscle_group: str = Field(description="주요 근육군 (예: 가슴, 등, 대퇴사두, 코어 등)")
    total_working_sets: int = Field(description="주당 총 본세트 수")
    suitability_comment: str = Field(description="해당 볼륨의 적정성 코멘트")

class CoachAdvice(BaseModel):
    nutrition_macro_guide: str = Field(description="목표에 맞춘 영양/식단 가이드 (초보자는 쉬운 식습관, 상급자는 매크로/칼로리)")
    four_week_progression: str = Field(description="4주간의 점진적 과부하/증량 가이드")
    general_warning: str = Field(description="주의사항 및 컨디션 조절 팁")

class WorkoutRoutineResponse(BaseModel):
    user_summary: UserSummary
    weekly_volume_analysis: List[WeeklyVolumeSummary]
    weekly_schedule: List[DayWorkoutPlan]
    coach_advice: CoachAdvice


# ----------------------------------------------------
# 2. 적응형 프롬프트 엔진
# ----------------------------------------------------
def generate_routine_gemini(user_input: str, api_key: str) -> WorkoutRoutineResponse:
    client = genai.Client(api_key=api_key)
    
    system_prompt = """
    당신은 15년 경력의 수석 운동 생리학자이자 맞춤형 피트니스 마스터 코치입니다.
    사용자의 입력과 선택된 숙련도(초보자 / 중급자 / 고급자)를 분석하여 맞춤형 운동 처방전을 작성하십시오.

    [★ 숙련도별 차별화 원칙 ★]
    1. 초보자 (Beginner / 입문~6개월 미만):
       - 언어 톤앤매너: 전문 용어(RIR, 템포, 전단력 등)를 일절 배제하고, 1:1 친절한 PT 선생님처럼 일상적인 쉬운 언어로 설명할 것.
       - 운동 종목: 머신 위주, 안정적인 맨몸 운동, 관절 부하가 적은 저위험 고효율 종목 위주.
       - 설명 디테일: 호흡법(들숨/날숨), 발/손 위치, '어디에 힘이 들어가야 하는지'를 감각적으로 서술할 것.
       - 전문 필드(tempo, rir, warmup_sets_protocol 등)는 빈 문자열("") 또는 생략할 것.

    2. 중급자 (Intermediate / 6개월~2년):
       - 언어 톤앤매너: 자극 부위의 고립, 점진적 증량 기법, RPE/RIR 개념 적용.
       - 운동 종목: 프리웨이트와 머신의 6:4 조화, 다관절 복합 운동 도입.
       - 설명 디테일: 목표 RIR(예: RIR 2), 본세트 무게 설정 기준, 웜업 세트 피라미드 제공.

    3. 고급자 / 선수급 (Advanced / 2년 이상):
       - 언어 톤앤매너: 철저히 데이터 및 생체역학 기반(Biomechanical).
       - 운동 종목: 세밀한 가동범위 조절, 앵글 변형(인클라인/디클라인), 슈퍼세트/드롭세트 등 고급 테크닉.
       - 설명 디테일: 정확한 템포(예: 3-1-1-0), 목표 RIR(1-0), 견갑/골반 토크 및 궤적 큐, 정확한 주당 볼륨 밸런스.

    [공통 필수 원칙]
    - 사용자가 지정한 부상 부위는 철저히 회피하거나 안전한 대체 운동을 배치할 것.
    - 세션 구성: Warm-up -> Main Workout -> Cool-down 구조 엄수.
    """

    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=user_input,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.75,
            response_mime_type="application/json",
            response_schema=WorkoutRoutineResponse,
        ),
    )
    
    return WorkoutRoutineResponse.model_validate_json(response.text)


# ----------------------------------------------------
# 3. Streamlit 웹 화면 (UI)
# ----------------------------------------------------
st.set_page_config(page_title="AI 맞춤형 운동 루틴 플래너", page_icon="🏋️", layout="wide")

st.title("🏋️ AI 맞춤형 운동 루틴 플래너")
st.caption("초보자에게는 가장 쉬운 가이드를, 상급자에게는 전문적 운동학 데이터를 맞춤 제공합니다.")

with st.sidebar:
    st.header("⚙️ 환경 설정")
    api_key_input = st.text_input(
        "Gemini API Key (무료)", 
        type="password", 
        value=os.environ.get("GEMINI_API_KEY", ""),
        help="Google AI Studio에서 발급받은 키를 입력하세요."
    )
    st.markdown("---")
    st.markdown("### 💡 빠른 테스트 예시")
    if st.button("🌱 초보자 예시 (무릎 통증 + 홈트)"):
        st.session_state["prompt_input"] = "운동 완전 처음입니다. 무릎이 약해서 스쿼트는 무섭고 집에서 3kg 덤벨로 주 3회 30분씩 뱃살 빼고 싶어요."
        st.session_state["exp_level_idx"] = 0
    if st.button("🔥 상급자 예시 (헬스장 + 벌크업)"):
        st.session_state["prompt_input"] = "헬스 3년 차 남성. 주 4회 60분 상하체 분할로 상부 가슴과 등 너비 보완하고 싶습니다. 데드리프트 가능."
        st.session_state["exp_level_idx"] = 2

if "prompt_input" not in st.session_state:
    st.session_state["prompt_input"] = ""
if "exp_level_idx" not in st.session_state:
    st.session_state["exp_level_idx"] = 0

# 1. 숙련도 선택 라디오 (가장 중요한 분기점)
level_options = [
    "🌱 초보자 (운동이 처음이거나 6개월 미만 - 쉬운 설명 중심)",
    "🌿 중급자 (운동 경력 6개월~2년 - 점진적 증량 및 자극 중심)",
    "🔥 고급자 (운동 경력 2년 이상 - 템포/RIR/역학적 큐 중심)"
]

selected_level = st.radio(
    "🏆 나의 운동 숙련도를 선택해 주세요:",
    level_options,
    index=st.session_state["exp_level_idx"]
)

# 2. 자유 요구사항 입력
user_text = st.text_area(
    "운동 목표, 장소, 보유 기구, 부상/통증 부위를 적어주세요:",
    value=st.session_state["prompt_input"],
    height=100,
    placeholder="예: 헬스장에서 주 3회 50분씩 운동할 예정이고, 허리 디스크가 약간 있어서 부담 없는 종목 위주로 전체적인 체력을 키우고 싶습니다."
)

# 3. 추가 옵션
col_opt1, col_opt2 = st.columns(2)
with col_opt1:
    style_option = st.selectbox(
        "선호 운동 스타일",
        ["균형잡힌 표준 루틴", "고립 위주 근비대 (보디빌딩)", "칼로리 소모 극대화 (서킷/인터벌)", "스트렝스 & 파워 중심", "맨몸/기능성 트레이닝"]
    )
with col_opt2:
    variety_option = st.radio("루틴 구성", ["기본 정석 종목 위주", "다양한 변형/보조 운동 포함"], horizontal=True)

generate_btn = st.button("🚀 맞춤 운동 처방전 생성하기", type="primary", use_container_width=True)

# ----------------------------------------------------
# 4. 결과 화면 렌더링
# ----------------------------------------------------
if generate_btn:
    if not api_key_input:
        st.error("⚠️ 사이드바에 Gemini API Key를 입력해 주세요.")
    elif not user_text.strip():
        st.warning("⚠️ 운동 목표나 상황을 입력해 주세요.")
    else:
        with st.spinner("AI 마스터 코치가 숙련도에 맞춘 최적의 처방전을 설계 중입니다..."):
            try:
                full_prompt = f"""
                [사용자 선택 숙련도]
                {selected_level}

                [사용자 요구사항]
                {user_text}

                [추가 요청]
                - 스타일: {style_option}
                - 루틴 구성 성향: {variety_option}
                """
                
                result = generate_routine_gemini(full_prompt, api_key_input)
                
                is_beginner = "초보자" in result.user_summary.experience_level_label or "Beginner" in result.user_summary.experience_level_label

                st.success(f"✅ {result.user_summary.experience_level_label} 맞춤 처방전이 완성되었습니다!")
                
                # 상단 요약 카드
                col1, col2, col3 = st.columns(3)
                with col1:
                    with st.container(border=True):
                        st.caption("🎯 운동 목표")
                        st.markdown(f"<div style='font-size: 15px; font-weight: 600;'>{result.user_summary.primary_goal}</div>", unsafe_allow_html=True)
                with col2:
                    with st.container(border=True):
                        st.caption("🔄 추천 분할")
                        st.markdown(f"<div style='font-size: 15px; font-weight: 600;'>{result.user_summary.training_split}</div>", unsafe_allow_html=True)
                with col3:
                    with st.container(border=True):
                        st.caption("⏱️ 주당 빈도 / 시간")
                        st.markdown(f"<div style='font-size: 15px; font-weight: 600;'>주 {result.user_summary.frequency_per_week}회 / {result.user_summary.duration_per_session_min}분</div>", unsafe_allow_html=True)

                st.info(f"💡 **코치의 설계 전략:** {result.user_summary.level_specific_strategy}")

                if result.user_summary.safety_considerations:
                    st.warning("🛡️ **부상 방지 조치:** " + ", ".join(result.user_summary.safety_considerations))

                # 주간 볼륨 분석 (중/고급자에게 특히 유용)
                if not is_beginner and result.weekly_volume_analysis:
                    with st.expander("📊 주간 부위별 세트 수(Volume) 밸런스 분석 보기", expanded=False):
                        vol_cols = st.columns(len(result.weekly_volume_analysis))
                        for v_idx, vol in enumerate(result.weekly_volume_analysis):
                            with vol_cols[v_idx]:
                                st.metric(label=vol.muscle_group, value=f"{vol.total_working_sets}세트", help=vol.suitability_comment)

                st.markdown("---")
                st.subheader("📅 상세 일별 루틴")

                tabs = st.tabs([f"Day {day.day_number}" for day in result.weekly_schedule])
                
                for idx, day in enumerate(result.weekly_schedule):
                    with tabs[idx]:
                        st.markdown(f"### {day.day_name} `(예상 소요: {day.estimated_duration_min}분)`")
                        st.caption(f"타깃 부위: {', '.join(day.target_muscle_groups)}")
                        
                        # 1. Warm-up
                        with st.expander("🔥 1단계: 웜업 (Warm-up)", expanded=False):
                            for w in day.warm_up:
                                st.markdown(f"- **{w.name}** ({w.duration_or_reps}): {w.guideline}")
                        
                        # 2. Main Workout (카드형 상세 렌더링)
                        st.markdown("#### 💪 2단계: 본운동 (Main Workout)")
                        for m in day.main_workout:
                            with st.container(border=True):
                                # 메인 헤더
                                m_col1, m_col2 = st.columns([3, 1])
                                with m_col1:
                                    st.markdown(f"#### {m.order}. {m.exercise_name} `({m.target_part})`")
                                with m_col2:
                                    st.markdown(f"**{m.sets}세트 × {m.reps}** | 휴식 `{m.rest_seconds}초`")
                                
                                # 초보자 뷰 vs 상급자 뷰
                                if is_beginner:
                                    st.markdown(f"👉 **운동 방법:** {m.easy_form_guide}")
                                    st.markdown(f"🫁 **호흡법:** {m.breathing_tip}")
                                    st.caption(f"💡 *이 운동을 하는 이유:* {m.why_this_exercise}")
                                else:
                                    # 중고급자용 전문 지표 태그
                                    tags = []
                                    if m.target_rir_or_rpe:
                                        tags.append(f"🔥 강도: `{m.target_rir_or_rpe}`")
                                    if m.tempo:
                                        tags.append(f"⏱️ 템포: `{m.tempo}`")
                                    if tags:
                                        st.markdown(" ".join(tags))
                                    
                                    if m.warmup_sets_protocol:
                                        st.caption(f"🏋️ **웜업 세트:** {m.warmup_sets_protocol}")
                                    if m.biomechanic_cue:
                                        st.markdown(f"🎯 **역학적 큐:** {m.biomechanic_cue}")
                                
                                # 대체 운동 토글
                                st.caption(f"🔄 어려울 때 대체 운동: **{m.alternative_exercise}**")
                        
                        # 3. Cool-down
                        with st.expander("🧘 3단계: 쿨다운 (Cool-down)", expanded=False):
                            for c in day.cool_down:
                                st.markdown(f"- **{c.name}** ({c.duration_or_reps}): {c.guideline}")

                # 코치 조언
                st.markdown("---")
                st.subheader("📋 전문 코치 처방전 요약")
                c_col1, c_col2 = st.columns(2)
                with c_col1:
                    st.markdown(f"🥗 **식단 및 영양 가이드:**\n\n{result.coach_advice.nutrition_macro_guide}")
                with c_col2:
                    st.markdown(f"📈 **4주 점진적 과부하 로드맵:**\n\n{result.coach_advice.four_week_progression}")
                
                st.warning(f"⚠️ **주의사항:** {result.coach_advice.general_warning}")

            except Exception as e:
                st.error(f"오류가 발생했습니다: {str(e)}")
