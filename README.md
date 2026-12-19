# CrimeXAI-USData

Mô hình AI có khả năng giải thích cho dự báo burglary theo không gian–thời gian trên dữ liệu Chicago.

- **P1:** tái lập quy trình XAI của Khalfa, Theinert & Hardyns (2025), *Computational Urban Science* 5:27, gồm XGBoost với gain, permutation, TreeSHAP, ALE và LIME.
- **P2:** Neural Additive Models (Agarwal et al., NeurIPS 2021), cùng với NA2M và EBM.
- **Đóng góp chính:** dùng NAM làm đáp án chuẩn (`f_i(x_i) − E[f_i]`) để đo độ trung thực của KernelSHAP, LIME và ALE trên dữ liệu crime thật.

## Dữ liệu

| Thành phần | Thiết lập |
|---|---|
| Crime | Chicago Data Portal `ijzp-q8t2`, `BURGLARY` tại nơi ở |
| Thời gian | 2015–2019 (tải thêm 2014 để tính biến trễ 52 tuần) |
| Chia dữ liệu | Train 2015–2017, val 2018, test 2019 |
| Lưới | 200 m, EPSG:26916 (UTM 16N) |
| Đơn vị | ô × tuần (thứ Hai đến Chủ nhật); chỉ giữ các tuần đủ 7 ngày |

Thông số nằm trong [configs/data.yaml](configs/data.yaml).

## Cài đặt

Cần Python 3.11 và [uv](https://docs.astral.sh/uv/).

```bash
make install        # tạo .venv, cài package cùng các công cụ dev, cài pre-commit hook
make check          # lint + test
```

## Chạy ETL

```bash
.venv/bin/python -m crime_xai.ingest.chicago_boundary
.venv/bin/python -m crime_xai.ingest.chicago_crime     # đặt SOCRATA_APP_TOKEN để tránh bị giới hạn tốc độ
.venv/bin/python -m crime_xai.features.build
```

Kết quả:

- `data/interim/burglary_residential.parquet`: các vụ đã lọc.
- `data/processed/grid_200m.parquet`: lưới (GeoParquet).
- `data/processed/crime_history.parquet`: bảng ô × tuần gồm `y`, `split` và các biến lịch sử crime.

## Cấu trúc

```
configs/            cấu hình YAML
src/crime_xai/
  ingest/           tải dữ liệu thô
  features/         lưới, tuần, biến
  models/           XGBoost, NAM, NA2M, EBM, logistic
  xai/              TreeSHAP, KernelSHAP, LIME, ALE, permutation, đáp án chuẩn từ NAM
  eval/             metric, đồng thuận, trung thực, ổn định
kaggle/             notebook mỏng, chỉ gọi `python -m crime_xai...`
experiments/        results/*.json, figures/
tests/
```

Quy ước code, quy tắc kiểm thử và quy trình commit: xem [CONTRIBUTING.md](CONTRIBUTING.md).
