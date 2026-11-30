"""이커머스 멀티모달 데이터 분석 파이프라인.

데이터(H&M 샘플, scripts/prepare_data.py로 생성):
    data/raw/hm_transactions.csv : 거래 1건 = 1행
    data/raw/hm_images.npy       : (N, H, W, 3) 상품 이미지 배열
    data/raw/hm_image_ids.npy    : (N,) 각 이미지의 article_id

사용 예:
    from src.pipeline import DataAnalyzer

    analyzer = DataAnalyzer(
        "data/raw/hm_transactions.csv",
        image_path="data/raw/hm_images.npy",
        image_ids_path="data/raw/hm_image_ids.npy",
    )
    (analyzer.load_data(date_cols=["t_dat"])
             .add_image_features(key_col="article_id")
             .add_text_features("prod_name")
             .handle_missing_values(strategy="median", group_col="club_member_status",
                                    columns=["age"]))
    outliers = analyzer.detect_outliers("price", threshold=1.5)
    rfm = analyzer.calculate_rfm("customer_id", "t_dat", "price")
    segments = analyzer.segment_customers()

설계 원칙:
    - self.raw_df(원본)는 건드리지 않고 self.df(작업본)만 수정 → 처리 전후 비교 가능
    - 상태를 바꾸는 메서드는 self를 반환 → 메서드 체이닝 가능
    - 임계값·전략·컬럼명은 모두 인자로 받음 → 다른 데이터셋에도 재사용 가능
"""

import numpy as np
import pandas as pd


class DataAnalyzer:
    """전처리 · 피처 엔지니어링 · 요약 통계 · RFM 을 담당하는 분석 클래스."""

    def __init__(self, data_path, image_path=None, image_ids_path=None):
        self.data_path = data_path
        self.image_path = image_path
        self.image_ids_path = image_ids_path

        self.raw_df = None          # 원본 (처리 전후 비교용으로 보존)
        self.df = None              # 작업본
        self.images = None          # (N, H, W, C) NumPy 배열
        self.image_ids = None       # (N,) 이미지별 키 (article_id)
        self.image_features = None  # 이미지 단위 피처 표 (N행)
        self.rfm = None             # 고객 단위 RFM 표

    # ------------------------------------------------------------------
    # 1. 로드
    # ------------------------------------------------------------------
    def load_data(self, date_cols=None, **read_kwargs):
        """CSV와 이미지 배열을 읽는다.

        Args:
            date_cols: 날짜로 파싱할 컬럼 목록 (예: ["t_dat"])
            **read_kwargs: pd.read_csv에 그대로 전달
        """
        self.raw_df = pd.read_csv(self.data_path, parse_dates=date_cols, **read_kwargs)
        self.df = self.raw_df.copy()

        if self.image_path is not None:
            self.images = np.load(self.image_path)
        if self.image_ids_path is not None:
            self.image_ids = np.load(self.image_ids_path)
            if self.images is not None and len(self.image_ids) != len(self.images):
                raise ValueError("이미지 수와 이미지 ID 수가 다릅니다.")
        return self

    # ------------------------------------------------------------------
    # 2. 피처 엔지니어링
    # ------------------------------------------------------------------
    def compute_image_stats(self, downsample=1):
        """이미지 N장의 평균·표준편차를 for문 없이 한 번에 계산한다.

        images.shape == (N, H, W, C)
          axis=(1, 2, 3) → 높이·너비·채널 방향으로 축소 → 이미지 1장당 숫자 1개 → shape (N,)
          axis=(1, 2)    → 높이·너비 방향으로만 축소 → 채널(R,G,B)별 평균 → shape (N, 3)

        Args:
            downsample: n이면 arr[:, ::n, ::n, :] 슬라이싱으로 n배 축소 후 계산
        """
        imgs = self.images[:, ::downsample, ::downsample, :].astype(np.float32)

        channel_mean = imgs.mean(axis=(1, 2))  # (N, 3)
        return pd.DataFrame({
            "img_mean": imgs.mean(axis=(1, 2, 3)),  # 밝기
            "img_std": imgs.std(axis=(1, 2, 3)),    # 대비(픽셀 값이 얼마나 퍼져 있나)
            "img_r_mean": channel_mean[:, 0],
            "img_g_mean": channel_mean[:, 1],
            "img_b_mean": channel_mean[:, 2],
        })

    def compute_image_advanced_stats(self, bins=8):
        """[보너스] 밝기 히스토그램과 엣지 강도를 NumPy 벡터 연산으로 계산한다.

        - 밝기 히스토그램: 흑백 변환 → 구간 번호 계산 → 이미지마다 구간별 픽셀 비율
          (np.histogram은 이미지 1장씩만 처리하므로, 이미지 번호를 offset으로 더해
           np.bincount 한 번으로 N장을 동시에 센다)
        - 엣지 강도: 인접 픽셀 간 밝기 차이의 평균 (np.diff). 무늬·디테일이 많을수록 큼
        """
        imgs = self.images.astype(np.float32)
        gray = imgs @ np.array([0.299, 0.587, 0.114], dtype=np.float32)  # (N, H, W)
        n = gray.shape[0]

        bin_idx = np.minimum((gray / 256 * bins).astype(np.int64), bins - 1).reshape(n, -1)
        offset = (np.arange(n) * bins)[:, None]
        counts = np.bincount((bin_idx + offset).ravel(), minlength=n * bins).reshape(n, bins)
        hist = counts / bin_idx.shape[1]

        edge_x = np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2))  # 가로 방향 변화
        edge_y = np.abs(np.diff(gray, axis=1)).mean(axis=(1, 2))  # 세로 방향 변화

        out = pd.DataFrame(hist, columns=[f"img_hist_{i}" for i in range(bins)])
        out["img_edge"] = (edge_x + edge_y) / 2
        return out

    def add_image_features(self, key_col="article_id", downsample=1,
                           advanced=False, bins=8):
        """이미지 피처를 계산해 key_col 기준으로 거래 표(self.df)에 붙인다.

        이미지는 '상품 단위'(N장), 거래는 '거래 단위'(여러 행)이므로
        이미지 피처 표를 만든 뒤 key_col로 merge한다.
        """
        if self.images is None or self.image_ids is None:
            raise ValueError("image_path와 image_ids_path를 지정하고 load_data()를 먼저 실행하세요.")

        feats = self.compute_image_stats(downsample=downsample)
        if advanced:
            feats = pd.concat([feats, self.compute_image_advanced_stats(bins=bins)], axis=1)
        feats.insert(0, key_col, self.image_ids)
        self.image_features = feats

        drop = [c for c in feats.columns if c != key_col and c in self.df.columns]
        self.df = self.df.drop(columns=drop).merge(feats, on=key_col, how="left")
        return self

    def add_text_features(self, text_col, prefix=None):
        """텍스트 컬럼에서 문자열 길이와 단어 수를 만든다. (.str 접근자 = 컬럼 전체에 벡터 연산)"""
        prefix = prefix or text_col
        text = self.df[text_col].fillna("").astype(str)
        self.df[f"{prefix}_len"] = text.str.len()
        self.df[f"{prefix}_word_count"] = text.str.split().str.len()
        return self

    # ------------------------------------------------------------------
    # 3. 결측치
    # ------------------------------------------------------------------
    def missing_report(self, df=None):
        """컬럼별 결측 개수와 비율(%)을 반환한다. (결측이 있는 컬럼만)"""
        df = self.df if df is None else df
        report = pd.DataFrame({
            "missing_count": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
        })
        return report[report["missing_count"] > 0].sort_values("missing_count", ascending=False)

    def handle_missing_values(self, strategy="median", group_col=None, columns=None,
                              fallback=True):
        """그룹별 통계로 결측치를 대치한다.

        Args:
            strategy: 'mean' | 'median' | 'mode' | 'drop'
            group_col: 그룹 기준 컬럼 (None이면 전체 통계)
            columns: 대치할 컬럼 목록 (None이면 결측이 있는 모든 컬럼)
            fallback: 그룹 전체가 결측이라 그룹 통계가 없을 때 전체 통계로 한 번 더 채울지

        transform()은 그룹 통계를 '원래 행 수 그대로' 돌려주므로 fillna에 바로 쓸 수 있다.
        """
        if columns is None:
            columns = self.df.columns[self.df.isna().any()].tolist()
        if isinstance(columns, str):
            columns = [columns]

        if strategy == "drop":
            self.df = self.df.dropna(subset=columns).reset_index(drop=True)
            return self

        def _mode(s):
            m = s.mode()
            return m.iloc[0] if not m.empty else np.nan

        for col in columns:
            if strategy == "mode":
                agg = _mode
            elif strategy in ("mean", "median"):
                if not pd.api.types.is_numeric_dtype(self.df[col]):
                    raise TypeError(f"'{col}'은 수치형이 아니라 {strategy}를 쓸 수 없습니다. 'mode'를 쓰세요.")
                agg = strategy
            else:
                raise ValueError(f"지원하지 않는 strategy: {strategy}")

            if group_col is not None:
                group_stat = self.df.groupby(group_col, dropna=False)[col].transform(agg)
                self.df[col] = self.df[col].fillna(group_stat)

            if fallback or group_col is None:
                overall = _mode(self.df[col]) if strategy == "mode" else self.df[col].agg(strategy)
                self.df[col] = self.df[col].fillna(overall)
        return self

    # ------------------------------------------------------------------
    # 4. 이상치 (IQR)
    # ------------------------------------------------------------------
    @staticmethod
    def iqr_bounds(series, threshold=1.5):
        """IQR 기반 (하한, 상한)을 반환한다.

        Q1 = 25% 지점, Q3 = 75% 지점, IQR = Q3 - Q1
        하한 = Q1 - threshold·IQR, 상한 = Q3 + threshold·IQR
        threshold가 클수록 경계가 넓어져 이상치로 판정되는 값이 줄어든다.
        """
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        return q1 - threshold * iqr, q3 + threshold * iqr

    def detect_outliers(self, column, threshold=1.5, df=None):
        """IQR 범위를 벗어난 행을 반환한다."""
        df = self.df if df is None else df
        lower, upper = self.iqr_bounds(df[column], threshold)
        return df[(df[column] < lower) | (df[column] > upper)]

    def outlier_summary(self, columns, threshold=1.5):
        """여러 컬럼의 IQR 경계와 이상치 개수/비율을 표로 반환한다."""
        rows = []
        for col in columns:
            lower, upper = self.iqr_bounds(self.df[col], threshold)
            n_out = len(self.detect_outliers(col, threshold))
            rows.append({"column": col, "lower": lower, "upper": upper,
                         "n_outliers": n_out, "pct": round(n_out / len(self.df) * 100, 2)})
        return pd.DataFrame(rows).set_index("column")

    def treat_outliers(self, column, threshold=1.5, method="clip", new_col=None):
        """이상치를 처리한다.

        Args:
            method: 'clip'   → 경계값으로 잘라냄 (행 수 유지, 극단값 영향만 줄임)
                    'remove' → 이상치 행 삭제
            new_col: clip 결과를 저장할 새 컬럼명. None이면 원래 컬럼을 덮어씀
                     (원래 값도 다른 분석에 필요할 때 사용. 예: RFM 금액은 원래 가격으로 계산)
        """
        lower, upper = self.iqr_bounds(self.df[column], threshold)
        if method == "clip":
            self.df[new_col or column] = self.df[column].clip(lower, upper)
        elif method == "remove":
            mask = self.df[column].between(lower, upper) | self.df[column].isna()
            self.df = self.df[mask].reset_index(drop=True)
        else:
            raise ValueError(f"지원하지 않는 method: {method}")
        return self

    # ------------------------------------------------------------------
    # 5. 요약 통계
    # ------------------------------------------------------------------
    def summary_stats(self, columns, df=None):
        """평균, 중앙값, 표준편차, 사분위수, 왜도를 표로 반환한다."""
        df = self.df if df is None else df
        d = df[columns]
        return pd.DataFrame({
            "mean": d.mean(),
            "median": d.median(),
            "std": d.std(),
            "min": d.min(),
            "q1": d.quantile(0.25),
            "q3": d.quantile(0.75),
            "max": d.max(),
            "iqr": d.quantile(0.75) - d.quantile(0.25),
            "skew": d.skew(),  # > 0 이면 오른쪽 꼬리가 긴 분포 (평균 > 중앙값)
        })

    def correlation(self, columns, method="pearson", df=None):
        """상관행렬을 반환한다. method: 'pearson' | 'spearman'"""
        df = self.df if df is None else df
        return df[columns].corr(method=method)

    def monthly_trend(self, date_col, amount_col, customer_col=None):
        """월별 매출(합계)·거래 수·(선택) 구매 고객 수를 반환한다."""
        month = self.df[date_col].dt.to_period("M")
        agg = {"revenue": (amount_col, "sum"), "n_transactions": (amount_col, "size")}
        if customer_col is not None:
            agg["n_customers"] = (customer_col, "nunique")
        out = self.df.groupby(month).agg(**agg)
        out.index = out.index.to_timestamp()
        out.index.name = "month"
        return out

    # ------------------------------------------------------------------
    # 6. RFM
    # ------------------------------------------------------------------
    @staticmethod
    def quantile_score(series, n_bins=5, higher_is_better=True):
        """값을 1~n_bins 점수로 바꾼다. 같은 값에는 반드시 같은 점수를 준다.

        rank(method='min', pct=True): 동점은 가장 낮은 순위를 공유 → 백분위(0~1]
        ceil(백분위 × n_bins)        : 백분위를 n_bins 구간으로 나눠 1~n_bins 점

        (흔히 쓰는 rank(method='first') + qcut은 동점자에게 서로 다른 점수를 임의로 준다.
         예: 1회 구매자가 63%면 똑같은 1회 구매자가 1점·2점·3점으로 갈림)
        """
        pct = series.rank(method="min", pct=True, ascending=higher_is_better)
        return np.ceil(pct * n_bins).clip(1, n_bins).astype(int)

    def calculate_rfm(self, customer_col, date_col, amount_col,
                      order_col=None, snapshot_date=None, n_bins=5, f_bins=None):
        """고객별 Recency/Frequency/Monetary 와 1~n_bins 점수를 계산한다.

        Args:
            customer_col: 고객 ID 컬럼
            date_col: 거래일 컬럼 (datetime)
            amount_col: 금액 컬럼 (행 단위 금액. 수량이 따로 있으면 미리 price*qty로 만들기)
            order_col: 주문 번호 컬럼. None이면 '구매한 날짜 수'를 Frequency로 쓴다
                       (H&M처럼 주문 번호가 없을 때: 같은 날 여러 상품 = 1회 방문)
            snapshot_date: Recency 기준일. None이면 데이터의 최종 거래일
            n_bins: 점수 구간 수 (기본 5 → 1~5점)
            f_bins: Frequency를 고정 구간으로 점수화할 경계값 (예: [0, 1, 2, 3, 5, np.inf]
                    → 1회=1점, 2회=2점, 3회=3점, 4~5회=4점, 6회+=5점).
                    None이면 R·M과 같은 분위수 방식(quantile_score) 사용

        점수 규칙:
            R: 최근일수록 좋음 → Recency가 작을수록 높은 점수
            F: 1회 구매자처럼 동점이 많으므로, 동점에 같은 점수를 주는 방식 사용
            M: 클수록 높은 점수
        """
        df = self.df
        snapshot = df[date_col].max() if snapshot_date is None else pd.Timestamp(snapshot_date)

        freq_src, freq_fn = (order_col, "nunique") if order_col else (date_col, "nunique")
        rfm = df.groupby(customer_col).agg(
            last_purchase=(date_col, "max"),
            Frequency=(freq_src, freq_fn),
            Monetary=(amount_col, "sum"),
        )
        rfm.insert(0, "Recency", (snapshot - rfm.pop("last_purchase")).dt.days)

        rfm["R_score"] = self.quantile_score(rfm["Recency"], n_bins, higher_is_better=False)
        if f_bins is not None:
            rfm["F_score"] = pd.cut(rfm["Frequency"], bins=f_bins,
                                    labels=range(1, len(f_bins))).astype(int)
        else:
            rfm["F_score"] = self.quantile_score(rfm["Frequency"], n_bins)
        rfm["M_score"] = self.quantile_score(rfm["Monetary"], n_bins)
        rfm["RFM_score"] = rfm[["R_score", "F_score", "M_score"]].sum(axis=1)

        self.snapshot_date = snapshot
        self.rfm = rfm
        return rfm

    # 우선순위 순서대로 적용 (위 규칙에 먼저 걸린 고객은 아래 규칙에서 제외)
    # R(최근성)과 F(반복 구매)를 축으로 나누고, VIP만 M(금액)까지 본다.
    #            F 낮음(1회성)    F 높음(재구매)
    #   R 높음   New              Loyal (+ M 높으면 VIP)
    #   R 중간   Potential        Loyal
    #   R 낮음   Churned          At Risk
    DEFAULT_SEGMENT_RULES = [
        ("VIP",      "R_score >= 4 and F_score >= 4 and M_score >= 4"),
        ("Loyal",    "R_score >= 3 and F_score >= 3"),
        ("At Risk",  "R_score <= 2 and F_score >= 3"),
        ("New",      "R_score >= 4 and F_score <= 2"),
        ("Churned",  "R_score <= 2 and F_score <= 2"),
    ]

    def segment_customers(self, rules=None, default_label="Potential"):
        """R/F/M 점수 규칙으로 세그먼트를 부여한다.

        Args:
            rules: [(세그먼트명, DataFrame.eval 조건식), ...] 우선순위 순서.
                   None이면 DEFAULT_SEGMENT_RULES 사용
            default_label: 어떤 규칙에도 해당하지 않는 고객의 세그먼트명
        """
        if self.rfm is None:
            raise ValueError("calculate_rfm()을 먼저 실행하세요.")
        rules = rules or self.DEFAULT_SEGMENT_RULES

        segment = pd.Series(default_label, index=self.rfm.index, dtype=object)
        assigned = pd.Series(False, index=self.rfm.index)
        for name, cond in rules:
            mask = self.rfm.eval(cond) & ~assigned
            segment[mask] = name
            assigned |= mask

        self.rfm["Segment"] = segment
        return self.rfm

    def segment_summary(self):
        """세그먼트별 고객 수·비중, 평균 R/F/M, 매출 비중을 반환한다."""
        if self.rfm is None or "Segment" not in self.rfm:
            raise ValueError("segment_customers()를 먼저 실행하세요.")
        s = self.rfm.groupby("Segment").agg(
            n_customers=("Recency", "size"),
            avg_recency=("Recency", "mean"),
            avg_frequency=("Frequency", "mean"),
            avg_monetary=("Monetary", "mean"),
            total_monetary=("Monetary", "sum"),
        )
        s.insert(1, "customer_pct", (s["n_customers"] / s["n_customers"].sum() * 100).round(1))
        s["revenue_pct"] = (s["total_monetary"] / s["total_monetary"].sum() * 100).round(1)
        return s.sort_values("total_monetary", ascending=False)

    # ------------------------------------------------------------------
    # 7. [보너스] 코호트 분석
    # ------------------------------------------------------------------
    def cohort_retention(self, customer_col, date_col):
        """첫 구매 월(코호트)별로, 이후 n개월째에 다시 구매한 고객 비율을 반환한다.

        행: 코호트(첫 구매 월), 열: 경과 개월 수(0 = 첫 구매 월), 값: 재구매율
        """
        dates = self.df[date_col]
        month_idx = dates.dt.year * 12 + dates.dt.month          # 월을 정수로 (벡터 연산)
        cohort_idx = month_idx.groupby(self.df[customer_col]).transform("min")
        period = month_idx - cohort_idx                           # 첫 구매 후 경과 개월

        cohort_label = pd.PeriodIndex.from_fields(
            year=(cohort_idx - 1) // 12, month=(cohort_idx - 1) % 12 + 1, freq="M")
        counts = (pd.DataFrame({"cohort": cohort_label, "period": period.to_numpy(),
                                "customer": self.df[customer_col].to_numpy()})
                  .groupby(["cohort", "period"])["customer"].nunique()
                  .unstack(fill_value=0))
        return counts.div(counts[0], axis=0)
