"""H&M 데이터에서 미션에 필요한 부분만 Kaggle API로 받아 분석용 샘플을 만드는 스크립트.

[이 스크립트의 역할]
  분석(src/pipeline.py, 노트북)과 분리된 '데이터 수집' 단계다.
  - kagglehub 라이브러리는 데이터 다운로드에만 쓰고, 분석 코드는 이 라이브러리를 쓰지 않는다.
  - 결과물은 CSV 1개 + NumPy 배열(.npy) 2개이고, 분석은 이 3개 파일만 읽는다.
  - 원본은 kagglehub 캐시(~/.cache/kagglehub)에 저장된다.

[무엇을 받는가 - kagglehub의 path 인자로 '파일 단위' 선택 다운로드]
  ※ path 없이 competition_download()를 부르면 이미지 10만여 장 포함 전체(30GB+)를 받으므로 쓰지 않는다.
  - articles.csv, customers.csv          : 전체 다운로드 (작음)
  - transactions_train.csv               : 전체 다운로드 1회 (행 단위 필터링은 API가 지원하지 않음)
                                           → 로컬에서 청크 단위로 읽으며 필요한 행만 남김
  - images/xxx/xxxxxxxxxx.jpg            : 선택한 상품의 이미지만 1장씩 다운로드

[만들어지는 파일]  (data/raw/, .gitignore 대상 → GitHub에는 올라가지 않음)
  - hm_transactions.csv : 거래 1건 = 1행 (거래 + 상품 정보 + 고객 정보)
  - hm_images.npy       : (N, H, W, 3) uint8 이미지 배열
  - hm_image_ids.npy    : (N,) 각 이미지의 article_id (hm_images와 같은 순서)

[사전 준비]
  1. pip install -r requirements.txt  (kagglehub 포함)
  2. Kaggle > Settings > API > "Create New Token" → kaggle.json을
     C:\\Users\\<사용자>\\.kaggle\\kaggle.json 에 저장
     (또는 환경변수 KAGGLE_USERNAME, KAGGLE_KEY 설정)
  3. 대회 페이지에서 Rules 동의 (안 하면 403 에러)
     https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/rules

[실행]
  python scripts/prepare_data.py
  python scripts/prepare_data.py --n-articles 400 --n-customers 3000 --seed 42
"""

import argparse
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt  # 이미지 읽기(imread)에만 사용
import numpy as np
import pandas as pd

COMPETITION = "h-and-m-personalized-fashion-recommendations"

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

OUT_CSV = RAW_DIR / "hm_transactions.csv"
OUT_IMAGES = RAW_DIR / "hm_images.npy"
OUT_IMAGE_IDS = RAW_DIR / "hm_image_ids.npy"

ARTICLE_COLS = [
    "article_id", "prod_name", "product_type_name", "product_group_name",
    "colour_group_name", "detail_desc",
]
CUSTOMER_COLS = ["customer_id", "age", "club_member_status"]


# ----------------------------------------------------------------------
# Kaggle API
# ----------------------------------------------------------------------
def download_file(remote_path):
    """대회 파일 1개만 다운로드하고 로컬 경로를 반환한다. (캐시에 있으면 다시 받지 않음)

    Kaggle이 파일을 .zip으로 보내는 경우:
    - CSV zip  : 그대로 둔다 (pandas가 zip을 직접 읽을 수 있음 → 3GB+ 압축 해제 불필요)
    - 이미지 zip: 같은 폴더에 압축을 푼다
    """
    try:
        import kagglehub
    except ImportError:
        sys.exit("kagglehub 패키지가 없습니다 → pip install -r requirements.txt")

    local = Path(kagglehub.competition_download(COMPETITION, path=remote_path))
    if local.suffix == ".zip" and not remote_path.endswith(".csv"):
        with zipfile.ZipFile(local) as zf:
            zf.extractall(local.parent)
        local = local.parent / Path(remote_path).name
    if not local.exists():
        raise FileNotFoundError(local)
    return local


def image_remote_path(article_id):
    """article_id → 대회 내 이미지 경로. 예) 108775015 → images/010/0108775015.jpg"""
    aid = f"{int(article_id):010d}"
    return f"images/{aid[:3]}/{aid}.jpg"


# ----------------------------------------------------------------------
# 1단계: 상품 선택 (판매량 집계)
# ----------------------------------------------------------------------
def count_article_sales(tx_path, chunksize):
    """거래 파일을 청크로 읽으며 상품별 판매 건수를 센다. (article_id 컬럼만 읽어 메모리 절약)"""
    counts = None
    reader = pd.read_csv(tx_path, usecols=["article_id"], dtype={"article_id": "int64"},
                         chunksize=chunksize)
    for i, chunk in enumerate(reader, 1):
        vc = chunk["article_id"].value_counts()
        counts = vc if counts is None else counts.add(vc, fill_value=0)
        print(f"\r  판매량 집계 중... {i * chunksize:,}행", end="", flush=True)
    print()
    return counts.sort_values(ascending=False)


def select_articles_with_images(sales, n_articles, pool_size, rng):
    """판매량 상위 pool_size개 중 무작위 순서로 이미지를 받아, 이미지가 있는 상품 n_articles개를 고른다.

    - 상위 상품만 고르면 거래가 많아 RFM의 Frequency가 잘 갈린다.
    - 그 안에서 무작위로 섞어 특정 기본템(검정 스타킹 등)만 몰리지 않게 한다.
    - 이미지가 없는 상품도 있으므로 다운로드 성공한 것만 채택한다.

    반환: {article_id: 로컬 jpg 경로}
    """
    pool = sales.index[:pool_size].to_numpy()
    candidates = rng.permutation(pool)

    selected = {}
    for aid in candidates:
        if len(selected) >= n_articles:
            break
        try:
            selected[int(aid)] = download_file(image_remote_path(aid))
        except Exception:  # 404(이미지 없음) 등은 건너뜀
            pass
        print(f"\r  이미지 다운로드 {len(selected)}/{n_articles}", end="", flush=True)
    print()

    if len(selected) < n_articles:
        print(f"  ⚠ 이미지가 있는 상품이 {len(selected)}개뿐입니다. --pool-size를 늘려보세요.")
    return selected


# ----------------------------------------------------------------------
# 2단계: 이미지 → NumPy 배열
# ----------------------------------------------------------------------
def resize_nearest(img, height, width):
    """NumPy 인덱싱만으로 최근접 이웃 리사이즈 (이미지 라이브러리 사용 X).

    원본 행/열 중 균등 간격의 인덱스를 골라 한 번에 뽑는다.
    arr[::n, ::n] 슬라이싱과 같은 원리지만, 원본 크기가 달라도 결과 크기를 고정할 수 있다.
    """
    if img.ndim == 2:                       # 흑백 → 3채널
        img = np.stack([img] * 3, axis=-1)
    img = img[..., :3]                      # 알파 채널 제거
    if img.dtype != np.uint8:               # 0~1 float인 경우
        img = (img * 255).clip(0, 255).astype(np.uint8)

    rows = np.linspace(0, img.shape[0] - 1, height).round().astype(int)
    cols = np.linspace(0, img.shape[1] - 1, width).round().astype(int)
    return img[rows[:, None], cols[None, :]]


def build_image_array(image_paths, height, width):
    """선택한 상품의 jpg를 읽어 (N, H, W, 3) 배열로 쌓는다.

    파일을 여는 것은 파일마다 해야 하므로 반복문을 쓴다.
    (평균/표준편차 같은 피처 계산은 분석 단계에서 이 배열에 벡터 연산으로 수행)
    """
    arrays = [resize_nearest(plt.imread(p), height, width) for p in image_paths]
    return np.stack(arrays).astype(np.uint8)


# ----------------------------------------------------------------------
# 3단계: 거래 필터링 + 결합
# ----------------------------------------------------------------------
def filter_transactions(tx_path, article_ids, chunksize):
    """선택한 상품의 거래만 남긴다 (청크 단위로 읽어 메모리 절약)."""
    keep = set(article_ids)
    parts = []
    reader = pd.read_csv(tx_path, dtype={"article_id": "int64", "customer_id": "string"},
                         chunksize=chunksize)
    for i, chunk in enumerate(reader, 1):
        parts.append(chunk[chunk["article_id"].isin(keep)])
        print(f"\r  거래 필터링 중... {i * chunksize:,}행", end="", flush=True)
    print()
    return pd.concat(parts, ignore_index=True)


def sample_customers(tx, n_customers, rng):
    """고객을 무작위로 n명 뽑고, 그 고객들의 거래만 남긴다."""
    customers = tx["customer_id"].unique()
    n = min(n_customers, len(customers))
    chosen = set(rng.choice(customers, size=n, replace=False))
    return tx[tx["customer_id"].isin(chosen)].reset_index(drop=True)


def enrich(tx, articles_path, customers_path):
    """거래에 상품 정보(텍스트·범주)와 고객 정보(나이 등)를 붙인다."""
    articles = pd.read_csv(articles_path, usecols=ARTICLE_COLS, dtype={"article_id": "int64"})
    customers = pd.read_csv(customers_path, usecols=CUSTOMER_COLS, dtype={"customer_id": "string"})
    out = tx.merge(articles, on="article_id", how="left")
    out = out.merge(customers, on="customer_id", how="left")
    return out


def print_summary(df, images):
    freq = df.groupby("customer_id")["t_dat"].nunique()
    print("\n===== 결과 요약 =====")
    print(f"거래 행 수      : {len(df):,}")
    print(f"컬럼 수         : {df.shape[1]}  {list(df.columns)}")
    print(f"고객 수         : {df['customer_id'].nunique():,}")
    print(f"상품(이미지) 수 : {df['article_id'].nunique():,}  / 이미지 배열 {images.shape}")
    print(f"기간            : {df['t_dat'].min()} ~ {df['t_dat'].max()}")
    print(f"구매일수(F) 분포: 1회 {(freq == 1).mean():.0%}, 2~4회 {freq.between(2, 4).mean():.0%}, "
          f"5회+ {(freq >= 5).mean():.0%}")
    print(f"결측치          :\n{df.isna().sum()[df.isna().sum() > 0].to_string()}")


# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-articles", type=int, default=400, help="이미지를 받을 상품 수")
    parser.add_argument("--pool-size", type=int, default=3000, help="상품을 고를 판매량 상위 후보 수")
    parser.add_argument("--n-customers", type=int, default=3000, help="샘플링할 고객 수")
    parser.add_argument("--img-height", type=int, default=96)
    parser.add_argument("--img-width", type=int, default=64, help="H&M 이미지는 세로형(약 3:2)")
    parser.add_argument("--chunksize", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delete-raw", action="store_true",
                        help="완료 후 대용량 원본(거래 파일, jpg) 삭제")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    print("[1/5] 표 데이터 다운로드 (캐시에 있으면 건너뜀)")
    articles_path = download_file("articles.csv")
    customers_path = download_file("customers.csv")
    tx_path = download_file("transactions_train.csv")
    print(f"  거래 파일: {tx_path}")

    print("[2/5] 상품별 판매량 집계")
    sales = count_article_sales(tx_path, args.chunksize)

    print("[3/5] 상품 선택 + 이미지 다운로드")
    image_paths = select_articles_with_images(sales, args.n_articles, args.pool_size, rng)
    article_ids = list(image_paths)
    images = build_image_array(image_paths.values(), args.img_height, args.img_width)

    print("[4/5] 거래 필터링 + 고객 샘플링 + 정보 결합")
    tx = filter_transactions(tx_path, article_ids, args.chunksize)
    tx = sample_customers(tx, args.n_customers, rng)
    df = enrich(tx, articles_path, customers_path)

    # 샘플링된 고객이 실제로 산 상품의 이미지만 남긴다
    used = np.isin(article_ids, df["article_id"].unique())
    image_ids = np.array(article_ids)[used]
    images = images[used]

    print("[5/5] 저장")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    np.save(OUT_IMAGES, images)
    np.save(OUT_IMAGE_IDS, image_ids)
    print(f"  → {OUT_CSV.relative_to(ROOT)}")
    print(f"  → {OUT_IMAGES.relative_to(ROOT)}")
    print(f"  → {OUT_IMAGE_IDS.relative_to(ROOT)}")

    print_summary(df, images)

    if args.delete_raw:
        tx_path.unlink(missing_ok=True)
        for p in image_paths.values():
            p.unlink(missing_ok=True)
        print("\n캐시의 대용량 원본(거래 파일, jpg) 삭제 완료")


if __name__ == "__main__":
    main()
