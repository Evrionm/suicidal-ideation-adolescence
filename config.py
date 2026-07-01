from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = REPO_ROOT
TABLES_DIR = REPO_ROOT
FIGURES_DIR = REPO_ROOT

RAW_DATA_FILE = REPO_ROOT / "rawdata_encoded.csv"
VARIABLE_SELECTION_XLSX = REPO_ROOT / "variable_selection.xlsx"
VARIABLE_SELECTION_XLSX_LEGACY = REPO_ROOT / "variable selection.xlsx"
VARIABLE_SELECTION_CSV = REPO_ROOT / "variable_selection.csv"
MDIS_URL = "https://mdis.mods.go.kr/index.do"

TARGET = "문28) 최근 1년 동안 죽고 싶다는 생각을 해 본 적이 있습니까?"
GENDER_COL = "성별_1"
SCHOOL_LEVEL_COL = "학교급_1"

SLEEP_COL = "문19/26) 평균_수면시간"
EXERCISE_COL = "문18/25) 학교 체육시간에 하는 운동을 제외하고 건강관리를 위해 특별히 하는 운동과 운동시간"
LEISURE_COL = "문32/42) 최근 1년 동안 평소 여가활동에 얼마나 만족했나요?"

PARENT_VIOLENCE = "부모님_체벌욕설"
PEER_VIOLENCE = "친구_폭력"
ONLINE_VIOLENCE = "온라인_폭력"

MODEL_PREDICTORS = [
    SLEEP_COL,
    EXERCISE_COL,
    LEISURE_COL,
    PARENT_VIOLENCE,
    PEER_VIOLENCE,
    ONLINE_VIOLENCE,
]

PSYCH_ITEMS = [
    "문21/30) 자기자신_최근1년동안 해당사항_1)이유 없이 외로운 적이 있다",
    "문21/30) 자기자신_최근1년동안 해당사항_2)이유 없이 불안한 적이 있다",
    "문21/30) 자기자신_최근1년동안 해당사항_3)이유 없이 슬프거나 우울한 적이 있다",
    "문21/30) 자기자신_최근1년동안 해당사항_4)가치 있는 사람이라고 생각한다",
    "문21/30) 자기자신_최근1년동안 해당사항_5)좋은 자질(장점)을 많이 가지고 있다고 생각한다",
    "문21/30) 자기자신_최근1년동안 해당사항_6)내가 자랑스러워할만한 것이 별로 없다",
]

ENGLISH_COLUMN_MAP = {
    GENDER_COL: "gender",
    TARGET: "suicidal_ideation_past_12m",
    SLEEP_COL: "avg_sleep_hours",
    EXERCISE_COL: "weekly_exercise_minutes_outside_pe",
    LEISURE_COL: "leisure_satisfaction_past_12m",
    PARENT_VIOLENCE: "parental_abuse_verbal_or_physical",
    PEER_VIOLENCE: "peer_violence_exposure",
    ONLINE_VIOLENCE: "online_violence_exposure",
    PSYCH_ITEMS[0]: "self_lonely_without_reason",
    PSYCH_ITEMS[1]: "self_anxious_without_reason",
    PSYCH_ITEMS[2]: "self_sad_or_depressed_without_reason",
    PSYCH_ITEMS[3]: "self_feels_worthy_person",
    PSYCH_ITEMS[4]: "self_has_many_strengths",
    PSYCH_ITEMS[5]: "self_little_to_be_proud_of_r",
    "문34/44) 가정^ 학교^ 사회 등에서 나의 인권 존중 정도_1)가정": "perceived_rights_respect_home",
    "문34/44) 가정^ 학교^ 사회 등에서 나의 인권 존중 정도_2)학교": "perceived_rights_respect_school",
    "문34/44) 가정^ 학교^ 사회 등에서 나의 인권 존중 정도_4)인터넷과 같은 온라인 공간": "perceived_rights_respect_online",
}

LIKERT_LABELS = {
    1: "strongly_disagree",
    2: "disagree",
    3: "agree",
    4: "strongly_agree",
}

GENDER_LABELS = {
    1: "male",
    2: "female",
}

SUICIDAL_IDEATION_LABELS = {
    1: "none",
    2: "sometimes",
    3: "often",
}

FREE_TIME_LABELS = {
    1: "very_dissatisfied",
    2: "somewhat_dissatisfied",
    3: "somewhat_satisfied",
    4: "very_satisfied",
}

RIGHTS_RESPECT_LABELS = {
    1: "not_respected_at_all",
    2: "mostly_not_respected",
    3: "mostly_respected",
    4: "highly_respected",
}
