# 쇼핑몰 단골 찾기: 멀티모달 EDA & RFM 고객 세분화

H&M 패션 쇼핑몰의 거래 데이터와 상품 이미지를 함께 분석해 **누가 자주 오고 많이 사는지** 찾고, 고객을 6개 그룹으로 나눠 그룹별 비즈니스 전략을 제안한다.

## 프로젝트 개요

| 단계 | 내용 |
|------|------|
| 멀티모달 처리 | 수치(가격·나이), 범주(상품군·색상), 날짜(구매일), 텍스트(상품명), **이미지 배열**을 하나의 분석 표로 통합 |
| 피처 엔지니어링 | 이미지 평균·표준편차를 NumPy 벡터 연산으로 계산 (반복문 대비 약 45배 빠름), 상품명 길이·단어 수 |
| EDA | 그룹별 결측치 대치, IQR 이상치 탐지, 기술통계·상관 분석, 시각화 6종 |
| 고객 세분화 | RFM 점수로 고객 3,000명을 VIP · Loyal · At Risk · New · Potential · Churned로 분류 |
| 보너스 | 이미지 밝기 히스토그램·엣지 강도, 코호트 재구매율, Plotly 인터랙티브 차트 |

모든 분석 로직은 `src/pipeline.py`의 **`DataAnalyzer` 클래스**에 있고, 노트북은 클래스를 불러와 실행하고 결과를 해석한다.

## 폴더 구조
```
ecommerce-rfm-analysis/
├── data/raw/                     # 분석용 데이터 (레포에 포함하지 않음, 아래 '데이터 준비' 참고)
├── images/                       # 노트북에서 저장한 차트
├── notebooks/
│   └── analysis_report.ipynb     # 분석 리포트 (실행 결과 포함)
├── scripts/
│   └── prepare_data.py           # Kaggle 원본 → 분석용 샘플 생성
├── src/
│   └── pipeline.py               # DataAnalyzer 클래스
├── requirements.txt              # 분석 환경
├── requirements-data.txt         # 데이터 수집 환경 (kagglehub)
├── MISSION_GUIDE.md              # 미션 진행 가이드 (학습용)
└── README.md
```

## 데이터 설명
| 항목 | 내용 |
|------|------|
| 출처 | [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) (Kaggle, 2022) |
| 라이선스 | Kaggle 대회 규칙에 따른 비상업·학습 목적 사용. 데이터 파일은 레포에 포함하지 않음 |
| 원본 규모 | 거래 약 3,180만 건, 고객 약 137만 명, 상품 약 10만 5천 개 |
| 샘플 규모 | 거래 6,298행 × 12컬럼, 고객 3,000명, 상품 이미지 215장 |
| 기간 | 2018-09-20 ~ 2020-09-22 |
| 데이터 유형 | 수치 / 범주 / 날짜 / 텍스트 / 이미지 배열 |

### 샘플 생성 방법 (`scripts/prepare_data.py`)
1. 상품별 판매량을 집계해 상위 3,000개 중 무작위로 상품 400개를 고르고, 이미지가 있는 상품만 채택
2. 해당 상품의 거래 중 고객 3,000명을 무작위 추출 (seed=42)
3. 상품 정보(`articles.csv`)와 고객 정보(`customers.csv`)를 결합
4. 이미지는 NumPy 인덱싱으로 96×64로 축소해 `.npy`로 저장

결과 파일:

| 파일 | 내용 |
|------|------|
| `data/raw/hm_transactions.csv` | 거래 1건 = 1행 (거래 + 상품 정보 + 고객 정보) |
| `data/raw/hm_images.npy` | `(215, 96, 64, 3)` 상품 이미지 배열 |
| `data/raw/hm_image_ids.npy` | 각 이미지의 `article_id` (거래와 이미지를 연결하는 키) |

> `kagglehub`는 미션 허용 라이브러리가 아니므로 **데이터 수집 스크립트에서만** 사용하고, 분석 코드(`src/`, `notebooks/`)에서는 쓰지 않는다. 이미지 축소도 이미지 라이브러리 없이 NumPy 인덱싱으로 직접 구현했다.

### 컬럼
| 컬럼 | 유형 | 설명 |
|------|------|------|
| `t_dat` | 날짜 | 구매일 (시간 정보 없음) |
| `customer_id` | ID | 고객 ID (해시 문자열) |
| `article_id` | ID | 상품 ID, 이미지와 연결하는 키 |
| `price` | 수치 | 상품 1개 가격 |
| `sales_channel_id` | 범주 | 판매 채널 (1, 2) |
| `prod_name` | 텍스트 | 상품명 |
| `product_type_name` | 범주 | 상품 종류 |
| `product_group_name` | 범주 | 상품 대분류 |
| `colour_group_name` | 범주 | 색상 |
| `detail_desc` | 텍스트 | 상품 설명 |
| `club_member_status` | 범주 | 멤버십 상태 |
| `age` | 수치 | 고객 나이 |

### 데이터 해석 시 주의점
공식 데이터 설명(Kaggle Data 탭)에 **명시된 것**과 **명시되지 않은 것**을 구분한다.

- **명시됨**: 1행은 상품 1개 구매이며, 중복 행은 같은 상품을 여러 개 산 것이다. 따라서 금액은 `price`를 그대로 합산한다.
- **명시됨**: 모든 상품에 이미지가 있지는 않다. 샘플은 이미지가 있는 상품만 사용했다.
- **명시되지 않음**: `price`의 단위와 통화. 실제 값이 0~0.1 수준이라 원래 가격이 아닌 변환된 값으로 보이며, 이 분석에서는 고객 간 **상대 비교**에만 사용한다.
- **명시되지 않음**: `sales_channel_id` 1, 2의 의미. 매장/온라인으로 추정하는 2차 자료가 있으나 공식 근거가 없으므로 "채널 1/채널 2"로만 표기한다.
- 주문번호가 없으므로 Frequency는 **고객별 구매한 날짜 수**로 정의한다 (같은 날 여러 상품 = 1회 방문).

## 실행 방법

### 1. 데이터 준비 (최초 1회)
1. Kaggle 계정의 **Settings → API**에서 토큰을 발급해 `~/.kaggle/access_token`(또는 `kaggle.json`)에 저장
2. [대회 Rules 페이지](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/rules)에서 규칙 동의
3. 실행 (거래 원본 다운로드 약 600MB, 이미지 약 400장. 완료 후 캐시는 삭제해도 된다)
```bash
pip install -r requirements-data.txt
python scripts/prepare_data.py
```

### 2. 분석 실행 (Python 3.12, pandas 2.2 이상)
```bash
pip install -r requirements.txt
jupyter notebook notebooks/analysis_report.ipynb
```

### 3. 클래스 사용 예
```python
from src.pipeline import DataAnalyzer

analyzer = DataAnalyzer("data/raw/hm_transactions.csv",
                        image_path="data/raw/hm_images.npy",
                        image_ids_path="data/raw/hm_image_ids.npy")
(analyzer.load_data(date_cols=["t_dat"])
         .add_image_features(key_col="article_id")      # 이미지 평균·표준편차 (벡터 연산)
         .add_text_features("prod_name")                 # 상품명 길이·단어 수
         .handle_missing_values(strategy="median", group_col="product_group_name", columns=["age"]))

outliers = analyzer.detect_outliers("price", threshold=1.5)   # IQR 이상치
rfm = analyzer.calculate_rfm("customer_id", "t_dat", "price") # R·F·M + 1~5점
analyzer.segment_customers()
analyzer.segment_summary()
```

| 메서드 | 역할 | 주요 파라미터 |
|--------|------|---------------|
| `load_data()` | CSV + 이미지 배열 로드 | `date_cols` |
| `add_image_features()` | 이미지 평균·표준편차(+ 보너스 피처) | `key_col`, `downsample`, `advanced` |
| `add_text_features()` | 문자열 길이·단어 수 | `text_col` |
| `handle_missing_values()` | 그룹별 통계로 결측 대치 | `strategy`, `group_col`, `columns` |
| `detect_outliers()` / `treat_outliers()` | IQR 이상치 탐지·처리 | `column`, `threshold`, `method` |
| `summary_stats()` / `correlation()` | 기술통계·상관행렬 | `columns`, `method` |
| `calculate_rfm()` | 고객별 R·F·M 및 점수 | `snapshot_date`, `n_bins`, `order_col`, `f_bins` |
| `segment_customers()` / `segment_summary()` | 규칙 기반 세분화와 요약 | `rules` |
| `cohort_retention()` | 첫 구매 월별 재구매율 | `customer_col`, `date_col` |

## 주요 분석 결과

| 분석 | 결과 |
|------|------|
| 이미지 피처 | 밝기(`img_mean`)와 대비(`img_std`)의 상관계수 **−0.77**. 작은 상품(신발 222, 액세서리 212)일수록 흰 배경이 넓어 밝다 |
| 결측치 | `age` 30건(0.48%)을 상품군별 중앙값으로 대치. 상품군별 나이 중앙값이 26.5~34.5세로 달라 전체 중앙값보다 적절 |
| 이상치 | `price` 이상치 76건(1.2%)은 바지·재킷 등 실제 고가 구매라 삭제하지 않고, RFM 금액은 원래 가격으로 계산 |
| 고객 구매 패턴 | 고객의 **63.4%가 1회 구매**. Frequency와 Monetary의 상관계수 **0.81** → 많이 쓴 고객 = 자주 온 고객 |
| 계절성 | 수영복 거래 비중이 4~6월 **32~33%**, 9~11월 **2~4%** |

## RFM 세분화 결과

- **Recency**: 기준일(최종 거래일 2020-09-22) − 마지막 구매일
- **Frequency**: 구매한 날짜 수
- **Monetary**: 구매 금액 합계 (변환된 가격 기준, 상대값)
- **점수**: 백분위 순위를 5구간으로 나눠 1~5점. 같은 값에는 같은 점수를 준다

| 세그먼트 | 규칙 | 고객 수 | 고객 비중 | 1인당 평균 구매금액 | 매출 비중 | 특징 |
|---------|------|--------|----------|-------------------|----------|------|
| **VIP** | R≥4, F≥4, M≥4 | 490 | 16.3% | 0.122 | **38.2%** | 최근에, 자주(평균 3.5회), 많이 산 핵심 고객 |
| **Loyal** | R≥3, F≥3 | 358 | 11.9% | 0.068 | 15.6% | 재구매(평균 2.5회)하는 충성 고객, VIP 승격 후보 |
| **At Risk** | R≤2, F≥3 | 249 | 8.3% | 0.070 | 11.2% | 재구매 경험이 있지만 평균 466일째 미구매 |
| **New** | R≥4, F≤2 | 589 | 19.6% | 0.028 | 10.7% | 최근(평균 114일 전) 첫 구매 |
| **Potential** | 나머지 | 359 | 12.0% | 0.032 | 7.3% | 1회 구매 후 반년 이상 지남 |
| **Churned** | R≤2, F≤2 | 955 | **31.8%** | 0.028 | 17.0% | 1회 구매 후 평균 520일째 미구매 |

![세그먼트별 고객 수와 매출 비중](images/08_bar_segments.png)

![R×F 점수별 고객 분포](images/09_heatmap_rf.png)

## 비즈니스 인사이트

### [인사이트 1] 고객 16%가 매출 38%를 만든다: VIP 이탈 방지가 최우선
- **(근거)** VIP는 490명(고객의 16.3%)이지만 매출의 **38.2%**를 차지한다. 1인당 구매 금액(0.122)은 New 고객(0.028)의 약 **4.4배**다. ([세그먼트 막대그래프](images/08_bar_segments.png))
- **(실행)** **VIP** 대상 → 신상품 사전 공개, 무료 반품 같은 전용 멤버십 혜택 제공 → VIP 유지율을 높여 매출의 40% 가까운 기반을 지킨다.
- **(검증)** 이 데이터에는 반품·마진 정보가 없어 VIP의 실제 수익 기여도는 확인할 수 없다. VIP가 반품도 많이 한다면 결론이 달라질 수 있으므로 **반품 데이터가 추가로 필요**하다.

### [인사이트 2] 재구매 경험이 있는 At Risk 고객 249명을 다시 데려와야 한다
- **(근거)** At Risk 고객은 평균 2.3회 구매한 재구매 고객이지만 마지막 구매 후 평균 **466일**이 지났다. 이 그룹이 매출의 **11.2%**를 차지했다. ([R×F 히트맵](images/09_heatmap_rf.png))
- **(실행)** **At Risk** 대상 → 과거 구매 상품군 기반 신상품 추천과 기간 한정 쿠폰 발송 → 재구매 경험이 있는 고객은 1회 구매 후 이탈한 고객(Churned)보다 복귀 가능성이 높으므로 같은 마케팅 비용으로 더 큰 효과를 기대한다.
- **(검증)** 실제 효과를 확인하려면 캠페인 대상과 비대상으로 나눈 **A/B 테스트 결과**가 필요하다. 또한 다른 채널(예: 오프라인)로 옮겨 간 고객이라면 이 샘플에서는 이탈로 보일 수 있다는 **반증 가능성**이 있다.

### [인사이트 3] 1회 구매 고객 63%를 두 번째 구매로 이끌어야 한다: 수영복 시즌을 활용
- **(근거)** 고객의 **63.4%가 1회만 구매**했고 이들의 매출 비중은 35.0%에 그친다. 반면 수영복 거래 비중은 4~6월 **32~33%**, 9~11월 **2~4%**로 계절성이 뚜렷하다. ([수영복 비중 라인차트](images/06b_line_swimwear_share.png))
- **(실행)** **New(589명)·Potential(359명)** 대상 → 3월 말에 수영복·여름 상품 시즌 오픈 알림 발송 → 수요가 몰리는 시기에 두 번째 구매를 유도해 Loyal 전환율을 높인다.
- **(검증)** 샘플은 판매량 상위 상품 위주로 뽑았기 때문에 수영복 비중이 전체 H&M보다 높을 수 있다. **전체 상품 기준 비중과 프로모션 일정 데이터**를 함께 확인해야 한다.

![월별 수영복 거래 비중](images/06b_line_swimwear_share.png)

## 한계
- 가격이 변환된 값이라 매출 규모를 실제 금액으로 말할 수 없다.
- 고객 3,000명, 상품 215개 샘플이라 전체 H&M 고객과 분포가 다를 수 있다.
- 판매 채널 1/2의 의미가 공개되지 않아 채널별 전략은 제안하지 않았다.

## 차트 목록
| 유형 | 파일 |
|------|------|
| 히스토그램 | [가격 분포](images/01_hist_price.png), [RFM 지표 분포](images/07_hist_rfm.png) |
| 박스플롯 | [가격 이상치 처리 전후](images/02_boxplot_price_outliers.png) |
| 막대그래프 | [상품군별 거래 수](images/03_bar_product_group.png), [세그먼트별 고객 수·매출 비중](images/08_bar_segments.png), [상품군별 밝기 히스토그램](images/11_bar_image_histogram.png) |
| 히트맵 | [상관행렬](images/04_heatmap_correlation.png), [R×F 고객 분포](images/09_heatmap_rf.png), [코호트 재구매율](images/12_heatmap_cohort.png) |
| 산점도 | [이미지 밝기 vs 대비](images/05_scatter_image_features.png), [구매 횟수 vs 금액](images/10_scatter_rfm_segments.png) |
| 라인차트 | [월별 매출](images/06_line_monthly_revenue.png), [월별 수영복 비중](images/06b_line_swimwear_share.png) |
| 인터랙티브 | [Plotly RFM 산점도](images/13_plotly_rfm.html) (다운로드 후 브라우저로 열기) |
