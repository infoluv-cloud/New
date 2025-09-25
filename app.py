import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st


# Streamlit page config
st.set_page_config(page_title="연령별 인구 현황 시각화", layout="wide")


# Plotly global font (avoid Korean garbling)
KOREAN_FONT_CANDIDATES: List[str] = [
    "Malgun Gothic",  # Windows 기본 한글 폰트
    "Apple SD Gothic Neo",
    "Noto Sans CJK KR",
    "Noto Sans KR",
    "Nanum Gothic",
]
pio.templates.default = "plotly_white"


def apply_korean_font(fig):
    fig.update_layout(font=dict(family=", ".join(KOREAN_FONT_CANDIDATES)))
    return fig


DATA_DIR = Path(__file__).resolve().parent
FILE_BY_SEX = DATA_DIR / "202508_202508_연령별인구현황_월간_남녀구분.csv"
FILE_TOTAL = DATA_DIR / "202508_202508_연령별인구현황_월간_남녀합계.csv"


@st.cache_data(show_spinner=False)
def load_raw_csv(path: Path) -> pd.DataFrame:
    # 데이터 파일은 반드시 CP-949로 읽기
    return pd.read_csv(path, encoding="cp949", low_memory=False)


def clean_region_name(text: str) -> str:
    if not isinstance(text, str):
        return str(text)
    # 예: "서울특별시  (1100000000)" -> "서울특별시"
    text = re.sub(r"\s*\([^\)]*\)\s*$", "", text)
    return text.strip()


def find_age_columns(columns: List[str], gender_hint: str | None = None) -> List[str]:
    # 열 이름에서 ".._0세" ~ ".._100세 이상" 패턴을 가진 열만 추출
    pattern_age = re.compile(r"_(\d+세|100세 이상)$")
    result = []
    for col in columns:
        if gender_hint is not None and gender_hint not in col:
            continue
        if pattern_age.search(col):
            result.append(col)
    return result


def col_to_age(col_name: str) -> int:
    # 열 이름에서 나이 정수 추출 (100세 이상은 100으로 취급)
    m = re.search(r"_(\d+)세$", col_name)
    if m:
        return int(m.group(1))
    if "100세 이상" in col_name:
        return 100
    return -1


def melt_by_gender(df: pd.DataFrame) -> pd.DataFrame:
    # 가정: 첫 열이 지역/행정구역
    region_col = df.columns[0]

    # 남/여 힌트가 섞여 있을 수 있어 각각 탐색
    female_cols = find_age_columns(list(df.columns), gender_hint="_여_")
    male_cols = find_age_columns(list(df.columns), gender_hint="_남_")

    # 일부 데이터는 남/여 표기가 다를 수 있어, 힌트 없이 백업 탐색
    if len(female_cols) == 0 or len(male_cols) == 0:
        age_cols = find_age_columns(list(df.columns))
        # 절반씩 남/여가 순서대로 있을 가능성 고려 (안전 장치)
        # 하지만 아래 로직은 마지막 수단이며, 기본은 명시적 남/여 열 사용
        female_cols = [c for c in age_cols if ("여" in c or "여자" in c or "_여_" in c)]
        male_cols = [c for c in age_cols if ("남" in c or "남자" in c or "_남_" in c)]

    # 최종 안전장치: 공집합이면 포기하지 말고 추정
    if len(female_cols) == 0 and len(male_cols) == 0:
        age_cols = find_age_columns(list(df.columns))
        # 앞부분을 여성, 뒷부분을 남성으로 가정
        half = len(age_cols) // 2
        female_cols, male_cols = age_cols[:half], age_cols[half: half + half]

    def melt_side(cols: List[str], gender_label: str) -> pd.DataFrame:
        if len(cols) == 0:
            return pd.DataFrame(columns=["지역", "나이", "성별", "인구"])
        part = df[[region_col] + cols].copy()
        part = part.rename(columns={region_col: "지역"})
        part = part.melt(id_vars=["지역"], var_name="col", value_name="인구")
        part["나이"] = part["col"].map(col_to_age)
        part["성별"] = gender_label
        part.drop(columns=["col"], inplace=True)
        return part

    female = melt_side(female_cols, "여자")
    male = melt_side(male_cols, "남자")

    melted = pd.concat([female, male], ignore_index=True)
    # 숫자형 변환
    melted["인구"] = (
        melted["인구"].astype(str).str.replace(",", "", regex=False).replace("", np.nan).astype(float)
    )
    melted["지역"] = melted["지역"].map(clean_region_name)
    melted.dropna(subset=["나이", "인구"], inplace=True)
    melted["나이"] = melted["나이"].astype(int)
    return melted


@st.cache_data(show_spinner=False)
def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    by_sex = load_raw_csv(FILE_BY_SEX)
    total = load_raw_csv(FILE_TOTAL)
    melted_sex = melt_by_gender(by_sex)

    # 합계 파일은 성별 구분이 없으므로 나이-합계만 추출
    region_col = total.columns[0]
    age_cols = find_age_columns(list(total.columns))
    if len(age_cols) == 0:
        # 백업: 모든 "세" 포함 열 시도
        age_cols = [c for c in total.columns if c.endswith("세") or "100세 이상" in c]
    total_part = total[[region_col] + age_cols].copy()
    total_part = total_part.rename(columns={region_col: "지역"})
    total_melt = total_part.melt(id_vars=["지역"], var_name="col", value_name="인구")
    total_melt["나이"] = total_melt["col"].map(col_to_age)
    total_melt.drop(columns=["col"], inplace=True)
    total_melt["인구"] = (
        total_melt["인구"].astype(str).str.replace(",", "", regex=False).replace("", np.nan).astype(float)
    )
    total_melt["지역"] = total_melt["지역"].map(clean_region_name)
    total_melt.dropna(subset=["나이", "인구"], inplace=True)
    total_melt["나이"] = total_melt["나이"].astype(int)

    return melted_sex, total_melt


def build_pyramid(df: pd.DataFrame, title: str):
    # 남성은 음수로 바꿔 좌우 대칭 형태
    plot_df = df.copy()
    plot_df["표시인구"] = np.where(plot_df["성별"] == "남자", -plot_df["인구"], plot_df["인구"])

    fig = px.bar(
        plot_df,
        x="표시인구",
        y="나이",
        color="성별",
        orientation="h",
        color_discrete_map={"남자": "#4C78A8", "여자": "#F58518"},
        title=title,
        labels={"표시인구": "인구(명)", "나이": "연령"},
        height=700,
    )
    # x축을 좌우 대칭으로 보여주고, 눈금을 절대값으로
    max_abs = int(np.nanmax(np.abs(plot_df["표시인구"].values))) if len(plot_df) else 0
    fig.update_layout(barmode="relative", xaxis=dict(tickformat=","))
    fig.update_xaxes(
        tickvals=[-max_abs, -max_abs // 2, 0, max_abs // 2, max_abs],
        ticktext=[f"{abs(v):,}" for v in [-max_abs, -max_abs // 2, 0, max_abs // 2, max_abs]],
        title_text="인구(명)",
    )
    fig.update_yaxes(title_text="연령(세)", categoryorder="array", categoryarray=sorted(plot_df["나이"].unique()))
    return apply_korean_font(fig)


def build_age_total_bar(df_total: pd.DataFrame, title: str):
    agg = df_total.groupby("나이", as_index=False)["인구"].sum()
    fig = px.bar(agg, x="나이", y="인구", title=title, labels={"인구": "인구(명)", "나이": "연령"})
    fig.update_traces(marker_color="#7A5195")
    return apply_korean_font(fig)


def build_gender_share(df_sex: pd.DataFrame, title: str):
    agg = df_sex.groupby("성별", as_index=False)["인구"].sum()
    fig = px.pie(agg, names="성별", values="인구", title=title, color="성별",
                 color_discrete_map={"남자": "#4C78A8", "여자": "#F58518"})
    fig.update_traces(textposition="inside", textinfo="label+percent")
    return apply_korean_font(fig)


def sidebar_controls(regions: List[str], min_age: int, max_age: int) -> Tuple[str, Tuple[int, int]]:
    st.sidebar.markdown("### 설정")
    region = st.sidebar.selectbox("지역을 선택하세요", options=regions, index=0)
    age_range = st.sidebar.slider("연령대 선택", min_value=min_age, max_value=max_age, value=(0, 100), step=1)
    return region, age_range


def main():
    st.title("연령별 인구 현황 대시보드")
    st.caption("데이터: 주민등록인구 통계 (CP-949)")

    try:
        df_sex, df_total = load_data()
    except Exception as e:
        st.error("CSV 로딩 중 오류가 발생했습니다. 파일 인코딩이 CP-949인지 확인하세요.")
        st.exception(e)
        return

    regions = sorted(df_sex["지역"].dropna().unique().tolist())
    min_age = int(min(df_sex["나이"].min(), df_total["나이"].min()))
    max_age = int(max(df_sex["나이"].max(), df_total["나이"].max()))

    region, (age_min, age_max) = sidebar_controls(regions, min_age, max_age)

    # 지역 및 연령 필터링
    mask_region = df_sex["지역"].eq(region)
    mask_age = df_sex["나이"].between(age_min, age_max)
    view_sex = df_sex[mask_region & mask_age].copy()

    mask_region_t = df_total["지역"].eq(region)
    mask_age_t = df_total["나이"].between(age_min, age_max)
    view_total = df_total[mask_region_t & mask_age_t].copy()

    # 상단 카드
    col1, col2, col3 = st.columns(3)
    with col1:
        tot = int(view_total["인구"].sum()) if len(view_total) else 0
        st.metric("선택 구간 총인구", f"{tot:,} 명")
    with col2:
        male_sum = int(view_sex.loc[view_sex["성별"] == "남자", "인구"].sum())
        st.metric("남자", f"{male_sum:,} 명")
    with col3:
        female_sum = int(view_sex.loc[view_sex["성별"] == "여자", "인구"].sum())
        st.metric("여자", f"{female_sum:,} 명")

    # 시각화
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("인구 피라미드")
        fig_pyr = build_pyramid(view_sex, f"{region} · {age_min}세~{age_max}세")
        st.plotly_chart(fig_pyr, use_container_width=True)

    with right:
        st.subheader("연령대 합계")
        fig_age_total = build_age_total_bar(view_total, "연령별 총인구")
        st.plotly_chart(fig_age_total, use_container_width=True)

        st.subheader("성별 비율")
        fig_share = build_gender_share(view_sex, "성별 구성 비율")
        st.plotly_chart(fig_share, use_container_width=True)

    st.markdown("---")
    st.caption("참고: 남자는 음수로 표현하여 좌우 대칭 형태의 피라미드를 만듭니다.")


if __name__ == "__main__":
    main()


