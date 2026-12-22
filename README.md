# CrimeXAI-USData

Mô hình AI có khả năng giải thích cho dự báo burglary theo không gian–thời gian trên dữ liệu Chicago.

- **P1:** tái lập quy trình XAI của Khalfa, Theinert & Hardyns (2025), *Computational Urban Science* 5:27, gồm XGBoost với gain, permutation, TreeSHAP, ALE và LIME.
- **P2:** Neural Additive Models (Agarwal et al., NeurIPS 2021), cùng với NA2M và EBM.
- **Đóng góp chính:** dùng NAM làm đáp án chuẩn (`f_i(x_i) − E[f_i]`) để đo độ trung thực của KernelSHAP, LIME và ALE trên dữ liệu crime thật.

## Dữ liệu

| Thành phần | Thiết lập |
|---|---|
| Crime | Chicago Data Portal `ijzp-q8t2`, `BURGLARY` tại nơi ở. Biến mục tiêu chính: nhóm `dwelling` (trong nhà); `dwelling+garage` dùng cho phân tích độ nhạy |
| Thời gian | 2015–2019 (tải thêm 2014 để tính biến trễ 52 tuần) |
| Chia dữ liệu | Train 2015–2017, val 2018, test 2019 |
| Ranh giới | Census cartographic boundary 2019 (`cb_2019_17_place_500k`), place GEOID 1714000 |
| Sử dụng đất | CMAP 2015 Land Use Inventory v1.0, gộp thành 11 lớp, chỉ tính phần trong ranh giới thành phố; giữ ô có ≥ 5% diện tích đất ở như P1 |
| Thời gian và thời tiết | Tuần ISO trong năm, tuần có ngày lễ liên bang; nhiệt độ và độ ẩm từ NOAA GSOD, lượng mưa từ NOAA GHCN-Daily (trạm O'Hare). Mặc định dùng thời tiết của chính tuần dự báo (`weather.lag_weeks: 0`) |
| Kinh tế–xã hội | ACS 5 năm 2015–2019 cấp block group (Cook, DuPage), nội suy theo diện tích vào ô sau khi cắt theo ranh giới thành phố: mật độ dân số, thu nhập trung vị, tỷ lệ thất nghiệp, tỷ lệ thuê nhà, tỷ lệ nhà trống, chỉ số đa dạng Simpson. Thu nhập bị Census ẩn thì lấy trung bình các ô lân cận |
| POI | OSM Illinois ngày 2018-01-01 (Geofabrik), 6 lớp hạ tầng: ngân hàng/ATM, trường học, khách sạn, ga tàu, trạm xe buýt, cảnh sát. Mỗi lớp có khoảng cách từ tâm ô đến POI gần nhất và số POI trong bán kính 400 m |
| Cơ sở kinh doanh | Giấy phép kinh doanh Chicago (BACP) còn hiệu lực ngày 2018-01-01, 4 lớp: quán bar (Tavern), cửa hàng rượu (Package Goods), cơ sở thực phẩm (Retail Food Establishment), cửa hàng bán lẻ (Limited Business License, hoạt động Retail Sale). Biến tính như POI. Dùng thay OSM vì OSM 2018 thiếu các cơ sở này ở khu thu nhập thấp |
| Hình thái đô thị | EPA Smart Location Database v3 (block group 2019): `intersection_density` (giao lộ cho người đi bộ trên dặm², D3B), `landuse_mix` (entropy giữa việc làm và hộ gia đình, D2A_EPHHM). Mỗi ô lấy trung bình theo diện tích chồng lấn trong thành phố |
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
.venv/bin/python -m crime_xai.ingest.chicago_crime
.venv/bin/python -m crime_xai.features.landuse
.venv/bin/python -m crime_xai.features.acs
.venv/bin/python -m crime_xai.features.poi
.venv/bin/python -m crime_xai.features.licenses
.venv/bin/python -m crime_xai.features.smart_location
.venv/bin/python -m crime_xai.features.build
.venv/bin/python -m crime_xai.reports.data_report
```

Nếu đã có file thô trong `data/raw/`, hai lệnh `ingest` sẽ dùng file đó thay vì tải lại. Đặt `SOCRATA_APP_TOKEN` (tùy chọn) để tránh bị giới hạn tốc độ.

### Khi cổng dữ liệu chặn IP (vd. IP Việt Nam bị lỗi 403)

Tải file thô trên một máy truy cập được (vd. server ở Singapore), rồi chép về `data/raw/`:

```bash
# 1. Trên máy local: in ra các lệnh curl, URL lấy từ configs/data.yaml
.venv/bin/python -m crime_xai.ingest.curl_commands

# 2. Trên server: chạy các lệnh vừa in, trong một thư mục trống
mkdir -p ~/chicago_raw && cd ~/chicago_raw
#    (dán các lệnh curl ở đây)

# 3. Trên máy local: chép file về rồi chạy ETL như trên
scp -r '<user>@<server>:~/chicago_raw/*' data/raw/
```

Bước 2 chỉ cần `curl`, không cần Python hay repo. Server chạy Windows thì thêm `--windows` ở bước 1 để in lệnh `curl.exe` cho PowerShell. Danh sách gồm mọi nguồn của các nhóm biến, tổng cộng khoảng 1,6 GB. Thêm `--missing` để chỉ in các file chưa có trong `data/raw/`. File ACS cần Census API key miễn phí (https://api.census.gov/data/key_signup.html): đặt `CENSUS_API_KEY` trước khi chạy bước 1, nếu không các dòng ACS bị bỏ qua. Không commit key. Sau khi đổi thời kỳ trong `configs/data.yaml`, cần in lại lệnh ở bước 1 vì tên file và câu truy vấn thay đổi theo.

Kết quả:

- `data/interim/burglary_residential.parquet`: các vụ đã lọc, kèm cột `location_group` (`dwelling`, `garage`, `yard`).
- `data/interim/burglary_location_by_year.csv`: tỷ lệ từng nhãn `location_description` theo năm, để phát hiện nhãn bị đổi giữa các năm.
- `data/interim/landuse_shares_200m.parquet`: tỷ lệ diện tích từng lớp sử dụng đất trong mỗi ô (chia cho diện tích cả ô, chỉ tính đất trong thành phố).
- `data/interim/acs_200m.parquet`: các biến kinh tế–xã hội của mỗi ô, kèm cờ `imputed_median_income` cho ô phải lấy thu nhập từ ô lân cận.
- `data/interim/poi_200m.parquet`: khoảng cách và số POI theo lớp của mỗi ô.
- `data/interim/licenses_200m.parquet`: như trên, cho các lớp cơ sở kinh doanh.
- `data/interim/smart_location_200m.parquet`: biến hình thái đô thị của mỗi ô, kèm cờ `imputed_*`.
- `data/processed/grid_200m.parquet`: lưới (GeoParquet), kèm tỷ lệ sử dụng đất và cột `kept`.
- `data/processed/panel_<nhóm>.parquet`: bảng ô × tuần (chỉ các ô được giữ) gồm `n_events`, `y`, `split`, các biến lịch sử crime, `city_share`, `lu_*`, `week_of_year`, `holiday`, `temp_c`, `rh`, `prcp_mm`, `pop_density`, `median_income`, `unemployment`, `renter_share`, `vacancy`, `diversity`, `dist_*`, `cnt_*`, `intersection_density`, `landuse_mix`, dựng từ các nhóm trong `crime.target_groups`. Bảng chính là `panel_dwelling.parquet`; phân tích độ nhạy: `.venv/bin/python -m crime_xai.features.build --target-groups dwelling garage`.
- `reports/data_report.md` và `reports/figures/`: báo cáo dữ liệu của panel hiện tại (tỷ lệ dương, dữ liệu thiếu, phân bố biến, nhãn `location_description`, độ nhạy theo `city_share`). Sinh lại sau mỗi lần dựng panel, trước khi tạo version Kaggle mới.
- `data/processed/manifest.json`: mỗi file panel một mục gồm số dòng, số ô, tỷ lệ dương theo split, kiểu cột, sha256 và commit đã dựng. Tên file giữ cố định, phiên bản do Kaggle Dataset quản lý.

## Kaggle Dataset

Panel được dùng để train qua Kaggle Dataset private `thesonmai/crimexai-chicago-panel` (khai báo ở mục `kaggle` trong `configs/data.yaml`). Sau khi dựng lại panel từ một commit sạch và sinh lại báo cáo:

```bash
.venv/bin/python -m crime_xai.kaggle_dataset --message "Mô tả thay đổi"
```

Lệnh chép panel, lưới, `manifest.json` và báo cáo vào `data/kaggle_upload/`, rồi tạo version mới (lần đầu thì tạo dataset). Lệnh dừng nếu file không khớp sha256 trong manifest hoặc panel được dựng khi còn thay đổi chưa commit. Thêm `--stage-only` để chỉ chuẩn bị thư mục. Cần token Kaggle (`make kaggle-token`).

## Thí nghiệm E1 (baseline)

LR và XGBoost hai nhánh: (a) undersample tập train rồi hiệu chỉnh Platt trên val như P1; (b) `scale_pos_weight`, không resample. Tham số ở `configs/e1.yaml`; XGBoost dừng sớm theo PR-AUC trên val 2018, kết quả báo trên test 2019 và trên các ô có `city_share ≥ 0.5`.

```bash
.venv/bin/python -m crime_xai.experiments.e1_baseline            # chạy local, CPU
```

Trên Kaggle, notebook `kaggle/e1_baseline/` clone repo, cài package bằng `--no-deps`, đọc panel từ Kaggle Dataset và ghi `results/e1_<mô hình>.json` (metric, cấu hình, sha256 của panel, commit, phiên bản thư viện), `predictions/` và `ckpt/` vào `/kaggle/working`:

```bash
.venv/bin/kaggle kernels push -p kaggle/e1_baseline
.venv/bin/kaggle kernels output thesonmai/crimexai-e1-baseline -p experiments/kaggle/e1_baseline
```

Tinh chỉnh XGBoost (Optuna, tham số ở mục `tuning` của `configs/e1.yaml`): mỗi nhánh tối đa 200 trial, tính cả các trial đã có trong study, chọn theo PR-AUC trên val 2018, có median pruning; sau đó train lại với tham số tốt nhất và ghi `results/e1_xgb_<nhánh>_tuned.json` cùng `results/e1_tuning_<nhánh>.csv`. Study lưu trong `tuning/e1_tuning.db`, chạy lại với `--resume-from` để tiếp tục. Trên Kaggle dùng notebook GPU `kaggle/e1_tuning/`:

```bash
.venv/bin/python -m crime_xai.experiments.e1_tuning --n-trials 2 --max-rounds 200   # chạy thử local
.venv/bin/kaggle kernels push -p kaggle/e1_tuning
.venv/bin/kaggle kernels output thesonmai/crimexai-e1-tuning -p experiments/kaggle/e1_tuning
```

Notebook `kaggle/e1_tuning/` chạy tiếp hai bước trên test 2019 ngay sau khi tinh chỉnh, với output của notebook baseline gắn làm input:

- `e1_bootstrap`: rút lại các tuần test (2000 lần, cùng một bộ tuần cho mọi mô hình), cho khoảng tin cậy 95% của ROC-AUC tuần, PR-AUC, hit rate và của chênh lệch so với XGBoost weighted đã tinh chỉnh.
- `e1_xai`: gain, permutation (5 lần, mức giảm ROC-AUC tuần) và mean |SHAP| (TreeSHAP trên GPU) như P1; ghi bảng xếp hạng, độ đồng thuận giữa ba thứ hạng, SHAP của mọi dòng test (`shap/`, không commit) và hình vào `figures/`.

Cả hai đọc `results/<exp_id>.json` nằm cạnh predictions hoặc checkpoint và dừng nếu mô hình được train trên panel có sha256 khác.

Ablation (`e1_ablation`, notebook GPU `kaggle/e1_ablation/`): XGBoost nhánh `scale_pos_weight` với tham số tốt nhất đã commit, lần lượt bỏ từng nhóm biến (nhóm khai báo ở mục `ablation` của `configs/e1.yaml`), thêm bản chỉ có lịch sử crime và bản có `hist_mean`, rồi bootstrap so mọi biến thể với bản đủ biến. `hist_mean` là số vụ trung bình mỗi tuần của ô trên mọi tuần trước tuần dự báo, tính thẳng từ panel; biến này nằm ngoài bộ biến của P1.

```bash
.venv/bin/kaggle kernels push -p kaggle/e1_ablation
.venv/bin/kaggle kernels output thesonmai/crimexai-e1-ablation -p experiments/kaggle/e1_ablation
```

Trên macOS, xgboost cần OpenMP: `brew install libomp`, hoặc chạy qua `make` (Makefile dùng thư viện OpenMP đi kèm scikit-learn).

## Thí nghiệm E2 (NAM, NA2M, EBM)

Cùng panel, cùng cách chia và cùng các thước đo như E1; tham số ở `configs/e2.yaml`. Cần thêm `torch` và `interpret-core` (`uv pip install --python .venv/bin/python -e ".[e2]"`); trên máy chỉ chạy test với dữ liệu giả.

- `e2_ebm` (CPU): EBM của `interpret`, 8 outer bag, 10 cặp tương tác do EBM tự chọn (FAST). Ghi bảng độ quan trọng của các term, shape function theo bin (`shapes/e2_ebm*.parquet`) và danh sách cặp, xếp theo độ mạnh.
- `e2_nam` (GPU): NAM-ExU (1 lớp ExU 1024 đơn vị) và NAM-MLP (64-64-32). Mỗi loại là ensemble 5 mô hình, BCE có `pos_weight`, output penalty, dropout và feature dropout; early stopping theo PR-AUC trên val 2018, Platt trên val. NA2M dùng phần chính như NAM-MLP, thêm mạng con cho 10 cặp của EBM. Ghi độ quan trọng của từng term (mean |f| trên test, sau khi trừ trung bình trên train) và shape function của từng thành viên ensemble (`shapes/`). Thành viên nào đã có checkpoint thì không train lại.

Trên Kaggle, chạy EBM trước; notebook NAM gắn output của `crimexai-e2-ebm` (để lấy cặp tương tác) và của `crimexai-e1-tuning`, rồi bootstrap so mọi mô hình E1 và E2 với XGBoost weighted đã tinh chỉnh (`results/e2_bootstrap.csv`):

```bash
.venv/bin/kaggle kernels push -p kaggle/e2_ebm
.venv/bin/kaggle kernels push -p kaggle/e2_nam      # sau khi e2_ebm chạy xong
.venv/bin/kaggle kernels output thesonmai/crimexai-e2-ebm -p experiments/kaggle/e2_ebm
.venv/bin/kaggle kernels output thesonmai/crimexai-e2-nam -p experiments/kaggle/e2_nam
```

NA2M được purify (Lengerich và cs. 2020) trước khi đọc độ quan trọng và shape function: mỗi term cặp được tính trên lưới 32 × 32 phân vị của train, phần trung bình theo hàng và cột (trọng số là tần suất của train trong từng ô lưới) chuyển về hai term chính. Dự báo không đổi.

Tinh chỉnh NAM (`e2_tuning`, mục `nam.tuning` của `configs/e2.yaml`): Optuna tìm learning rate, weight decay, output penalty, dropout, feature dropout và mũ của `pos_weight` cho NAM-MLP và NAM-ExU, mỗi trial train 1 mô hình, chọn theo PR-AUC trên val 2018; sau đó train lại ensemble 5 mô hình (`results/e2_<mô hình>_tuned.json`). Notebook GPU `kaggle/e2_tuning/` gắn output của `crimexai-e2-nam`, `crimexai-e2-ebm` và `crimexai-e1-tuning`, purify NA2M từ các checkpoint có sẵn, tinh chỉnh, rồi bootstrap so mọi mô hình với XGBoost weighted đã tinh chỉnh:

```bash
.venv/bin/kaggle kernels push -p kaggle/e2_tuning
.venv/bin/kaggle kernels output thesonmai/crimexai-e2-tuning -p experiments/kaggle/e2_tuning
```

### E3: so sánh XAI

`e3_xai` (cấu hình `configs/e3.yaml`) giải thích XGBoost weighted đã tinh chỉnh và NAM-MLP đã tinh chỉnh từ checkpoint có sẵn. Margin là logit trước Platt.

- Mẫu: 500 dòng test 2019 cho mỗi tầng TP/FP/FN/TN, trong đó "dự báo dương" là top 5% ô của tuần theo XGBoost. Background là 100 dòng train.
- XGBoost: TreeSHAP, KernelSHAP (`l1_reg` tắt, mọi biến đều có giá trị), LIME quartile và LIME liên tục.
- NAM: đáp án chuẩn `f_i(x_i) − mean_B f_i` (B là background), so với KernelSHAP và LIME trên chính NAM: MAE, Pearson, Spearman, Jaccard@10, đúng dấu trên top 10.
- Deletion/insertion: các biến bị bỏ lấy giá trị của từng dòng background, margin lấy trung bình trên background.
- Ổn định: 10 seed LIME, 5 seed KernelSHAP, 5 thành viên NAM, 5 seed XGBoost (4 bản train lại với cùng tham số), và xếp hạng của từng tuần test so với cả năm.
- Hiệu ứng: ALE của hai mô hình, SHAP dependence của XGBoost và shape function của NAM cho 8 biến đứng đầu. Với NAM, ALE phải trùng shape function.

Notebook GPU `kaggle/e3_xai/` gắn output của `crimexai-e1-tuning`, `crimexai-e2-tuning` và `crimexai-e2-ebm`:

```bash
.venv/bin/kaggle kernels push -p kaggle/e3_xai
.venv/bin/kaggle kernels output thesonmai/crimexai-e3-xai -p experiments/kaggle/e3_xai
```

Báo cáo `reports/e3_report.md` và các hình `reports/figures/e3_*.png` sinh từ kết quả đã commit, chạy trên máy trong vài giây:

```bash
.venv/bin/python -m crime_xai.reports.xai_report
```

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
