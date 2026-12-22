"""README.md를 저장된 실험 결과로 다시 만듭니다. 표의 숫자는 artifacts에서 읽습니다."""

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "artifacts"
V1 = ROOT / "experiments" / "v1"


def load(name, folder=A):
    return json.loads((folder / f"{name}.json").read_text())


def summary_row(label, v):
    return (
        f"| {label} | {v['tp'] + v['fn']}건 중 {v['tp']}건 | {v['fp']}건 "
        f"| {v['fail_recall']:.3f} | {v['fail_precision']:.3f} | {v['pr_auc']:.3f} |"
    )


metrics = load("metrics")
temporal = load("temporal_metrics")
ci = load("confidence_intervals")
selected = load("metadata")["selected_model"]
v1_selected = load("metadata", V1)["selected_model"]
v1 = load("metrics", V1)[v1_selected]
cv = pd.read_csv(A / "cv_summary.csv").set_index("model").loc[selected]

summary = "\n".join(
    [
        "| 평가 | 찾은 불량 | 잘못 울린 경보 | Recall | Precision | AP |",
        "|---|---|---:|---:|---:|---:|",
        summary_row("v1 (Logistic Regression)", v1),
        summary_row("v2 (Random Forest), 같은 테스트 데이터", metrics[selected]),
        summary_row("v2, 시간순으로 나눠 다시 학습하고 평가", temporal["metrics"]),
    ]
)
comparison = "\n".join(
    [
        "| 모델 | Recall | Precision | F1 | AP | 찾음 / 놓침 / 잘못 울림 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    + [
        f"| {name} | {v['fail_recall']:.3f} | {v['fail_precision']:.3f} | {v['f1']:.3f} "
        f"| {v['pr_auc']:.3f} | {v['tp']} / {v['fn']} / {v['fp']} |"
        for name, v in metrics.items()
    ]
)
cv_note = (
    f"모델은 이 표가 아니라 교차검증 점수로 골랐습니다. 고른 모델은 `{selected}`이고, "
    f"교차검증 AP는 평균 {cv['mean']:.3f}, 표준편차 {cv['std']:.3f}입니다. "
    f"테스트 결과를 다시 뽑아 계산한(bootstrap) 95% 구간은 "
    f"Recall {ci['fail_recall']['lower']:.3f}~{ci['fail_recall']['upper']:.3f}, "
    f"AP {ci['pr_auc']['lower']:.3f}~{ci['pr_auc']['upper']:.3f}입니다. "
    "모델을 고르는 과정에서 생기는 차이는 이 구간에 들어 있지 않습니다."
)

text = f"""# SECOM Manufacturing AI

[![Verify portfolio](https://github.com/lukemin-dev/semiconductor-manufacturing-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/lukemin-dev/semiconductor-manufacturing-ai/actions/workflows/ci.yml)

반도체 공정의 센서 데이터로 불량을 찾아보는 개인 프로젝트입니다. UCI에 공개된 SECOM 데이터로 모델을 학습했고, 예측과 경보를 DB에 저장해 나중에 다시 볼 수 있게 했습니다.

![예측 화면](docs/dashboard.png)

실제 공장에서 쓴 것은 아닙니다. 불량이 워낙 적은 데이터라 성능이 높지 않고, 시간순으로 나눠 평가하면 더 떨어집니다. 그 결과도 아래에 그대로 적었습니다.

Python, scikit-learn, XGBoost, FastAPI, PostgreSQL, Streamlit, Docker를 썼습니다.

## 실행

Docker와 Docker Compose가 필요합니다. 데이터와 학습한 모델이 저장소에 들어 있어서 바로 켤 수 있습니다.

```bash
git clone https://github.com/lukemin-dev/semiconductor-manufacturing-ai.git
cd semiconductor-manufacturing-ai
docker compose up --build -d
```

- 화면: http://localhost:8501
- API 문서: http://localhost:8000/docs

화면에서 Demo Lot과 샘플을 고르고 **예측 및 이력 저장**을 누르면 결과와 이력이 나옵니다. 경보가 뜨면 확인했다고 표시할 수 있습니다. 켜지는 동안 오류가 보이면 잠시 뒤 새로고침하세요.

끌 때는 `docker compose down`을 씁니다. DB에 쌓인 이력은 남습니다. DB 계정은 로컬에서 쓰는 기본값이고 로그인 기능이 없으니, 외부에 그대로 공개하면 안 됩니다.

## 결과

전체 1,567건 중 불량은 104건(6.64%)입니다. 전부 정상이라고 답해도 정확도가 93.4%라서, 정확도 대신 불량을 얼마나 찾았는지(Recall)와 경보가 얼마나 맞았는지(Precision)를 봤습니다.

{summary}

숫자를 볼 때 알아 둘 점이 있습니다.

- v2를 평가한 테스트 데이터는 v1 때 이미 본 것입니다. 모델을 고르는 데 쓰지는 않았지만, 처음 보는 데이터로 검증했다고 말할 수는 없습니다.
- 학습에 쓴 데이터도 783건에서 1,175건으로 늘었습니다. 좋아진 것 중 얼마가 방법을 바꾼 덕분인지는 나눠서 말하기 어렵습니다.
- 시간순 평가는 앞의 60%로 학습하고, 다음 20%로 경보 기준을 정한 뒤, 마지막 20%로 했습니다. 이것도 이미 살펴본 데이터라 새 데이터로 확인한 것은 아닙니다. 성능이 떨어진 이유가 데이터가 달라져서인지 표본이 적어서인지도 이 실험만으로는 알 수 없습니다.

<details>
<summary>같은 테스트 데이터 392건으로 모델을 모두 비교한 표</summary>

{comparison}

AP는 Average Precision입니다. {cv_note} IsolationForest는 정상 데이터만으로 학습했지만 경보 기준을 정할 때 불량 표시를 썼습니다.

</details>

## 고친 것

- 맨 처음 코드는 테스트 결과를 보고 모델을 골랐습니다. 그러면 점수가 실제보다 좋게 나올 수 있어서 없앴습니다. IsolationForest 점수를 테스트 데이터 범위에 맞추던 부분도 뺐습니다.
- v1은 불량이 26건뿐인 검증 데이터 하나로 모델을 골랐는데, 그 모델이 테스트에서는 점수가 낮았습니다. v2는 학습 데이터 안에서 5-fold 교차검증을 3번 반복해 고릅니다.
- 빈 값 채우기, 표준화, 변수 고르기를 fold마다 그 안의 학습 데이터로만 합니다.
- 경보가 너무 많이 울리지 않도록, 경보가 전체의 30%를 넘지 않는 선에서 F2가 가장 높은 기준을 고릅니다. 30%는 시연하려고 정한 값이라 실제 공장 기준과는 다르고, 새 데이터에서도 지켜진다는 보장은 없습니다.

## 경보가 왜 울렸는지 보기

변수 하나를 학습 데이터의 중앙값으로 바꿔 보고 점수가 얼마나 달라지는지 계산합니다. 가장 많이 달라진 변수 5개를 보여 줍니다. SHAP은 아닙니다.

![경보 이유와 저장된 이력](docs/dashboard-detail.png)

이 데이터는 변수 이름이 가려져 있고 변수끼리 얽혀 있어서, 여기 나온 변수가 불량의 실제 원인이라고 말할 수는 없습니다. 위험 점수도 불량 확률이 아닙니다. Demo Lot은 시연하려고 25개씩 묶은 가상의 묶음입니다.

## 구조

```mermaid
flowchart LR
    A[SECOM 데이터] --> B[전처리와 교차검증]
    B --> C[모델]
    C --> D[FastAPI]
    E[Streamlit 화면] --> D
    D --> F[(PostgreSQL)]
    F --> E
```

| API | 하는 일 |
|---|---|
| `GET /health` | 모델 버전과 DB 연결 확인 |
| `GET /model` | 모델 정보, 입력 형식, 경보 기준 |
| `POST /predict` | 예측하고 입력, 결과, 경보를 한 번에 저장 |
| `GET /history?lot_id=DEMO-000` | 저장된 예측 조회 (최근 500개까지) |
| `POST /alerts/{{prediction_id}}/acknowledge` | 경보를 확인했다고 표시 |

테이블은 네 개이고 `sql/schema.sql`에 있습니다. 같은 입력으로 두 번 예측하면 기록도 두 개가 남습니다.

## 다시 학습하기

Python 3.12로 돌립니다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
python scripts/download_data.py  # 데이터가 이미 있으면 생략
python scripts/improve.py --repeats 3 --max-alert-rate 0.30
python scripts/temporal_check.py
python scripts/write_report.py   # 이 README를 다시 만듭니다
```

`artifacts/`에 있는 결과를 덮어씁니다. 끝나면 Docker를 다시 빌드해야 화면에 반영됩니다. v1의 결과는 `experiments/v1`에 따로 남겨 뒀습니다.

테스트는 `pytest -q`로 돌립니다. GitHub Actions에서는 PostgreSQL을 붙여 같은 테스트를 돌리고 Docker 빌드까지 확인합니다. 직접 확인한 범위는 [docs/VERIFICATION.md](docs/VERIFICATION.md)에 적었습니다.

## 데이터

[UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom), McCann & Johnston (2008), [DOI: 10.24432/C54305](https://doi.org/10.24432/C54305), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

- 공식 설명에는 변수가 591개라고 되어 있는데, 실제 파일을 읽으면 590개입니다.
- 비어 있는 값이 4.54%이고 중복된 행은 없습니다. 40% 넘게 비어 있거나 값이 하나뿐인 변수는 빼고, 나머지 빈 값은 중앙값으로 채웠습니다.
- 출처와 파일의 SHA-256은 `artifacts/data_manifest.json`에 있습니다.

## 아직 부족한 것

- 다른 시기나 다른 공장의 데이터로는 확인하지 못했습니다.
- 위험 점수를 실제 불량 확률에 맞추는 보정을 하지 않았습니다.
- 로그인과 권한, DB 마이그레이션, 모델을 바꾸거나 되돌리는 기능이 없습니다.

AI 코딩 도구를 함께 써서 만들었습니다.
"""
(ROOT / "README.md").write_text(text, encoding="utf-8")
