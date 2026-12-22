# Changelog

Lịch sử thay đổi của bảng đặc trưng (Kaggle Dataset) và pipeline.

## [Unreleased]

- Lưới 200 m (EPSG:26916), bảng ô × tuần 2015–2019 với 2014 làm lịch sử.
- Biến lịch sử crime: `lag_{1,2,4,8,52}w`, `ring{1,2}_{1,2,4}w`.
- Cột `n_events` (số vụ trong ô–tuần), dùng để tính hit rate và PAI.
- Nhóm địa điểm `dwelling` / `garage` / `yard`; biến mục tiêu chính chỉ gồm `dwelling`, file đầu ra đặt tên theo nhóm mục tiêu.
- Tỷ lệ 11 lớp sử dụng đất CMAP 2015 (`lu_*`), chỉ tính đất trong ranh giới thành phố; giữ ô có ≥ 5% đất ở (10.470 / 15.600 ô).
- Cột `city_share`: phần diện tích ô nằm trong thành phố, dùng cho phân tích độ nhạy ở các ô biên.
- Bảng đặt tên cố định `panel_<nhóm>.parquet` kèm `manifest.json`; phiên bản do Kaggle Dataset quản lý.
- Biến thời gian `week_of_year`, `holiday` và thời tiết tuần `temp_c`, `rh`, `prcp_mm` (trạm O'Hare), lấy đúng tuần dự báo.
- Biến kinh tế–xã hội từ ACS 2015–2019 cấp block group: `pop_density`, `median_income`, `unemployment`, `renter_share`, `vacancy`, `diversity`. Thu nhập thiếu ở 134 ô được giữ, lấy trung bình các ô lân cận. Build dừng nếu panel còn giá trị thiếu.
- POI hạ tầng từ OSM (bản 2018-01-01), 6 lớp: `dist_<lớp>` (m, đến POI gần nhất, tính cả POI cách ranh giới tối đa 2 km) và `cnt_<lớp>` (số POI trong 400 m).
- Cơ sở kinh doanh từ giấy phép Chicago còn hiệu lực ngày 2018-01-01: `bar`, `liquor_store`, `food`, `shop`, cùng dạng `dist_` / `cnt_` như POI.
- Hình thái đô thị từ EPA Smart Location Database v3: `intersection_density` (D3B), `landuse_mix` (D2A_EPHHM).
- Báo cáo dữ liệu `reports/data_report.md` sinh từ panel và `manifest.json`.
- Upload lên Kaggle Dataset private `thesonmai/crimexai-chicago-panel` (version 1: panel dựng từ commit `13ba01d`), giấy phép ODbL vì có biến từ OpenStreetMap.
- E1 baseline: LR và XGBoost hai nhánh (undersample + Platt; `scale_pos_weight`), notebook Kaggle chạy CPU.
- Tinh chỉnh XGBoost bằng Optuna cho hai nhánh E1, study SQLite tiếp tục được, notebook Kaggle chạy GPU.
- Bootstrap ghép cặp theo tuần test cho các mô hình E1 (`e1_bootstrap`): khoảng tin cậy của từng metric và của chênh lệch so với một mô hình mốc.
- XAI toàn cục kiểu P1 cho XGBoost (`e1_xai`): gain, permutation (mức giảm ROC-AUC tuần) và mean |SHAP| từ TreeSHAP của xgboost, kèm độ đồng thuận giữa ba thứ hạng và hình.
- Nới khoảng tìm kiếm khi tinh chỉnh (tham số tốt nhất của 100 trial đầu nằm ở biên cũ), tăng lên 200 trial mỗi nhánh, chạy tiếp từ study đã commit. Notebook Kaggle `e1_tuning` chạy luôn bootstrap và XAI trên GPU, đọc output của notebook baseline.
- Bảng ánh xạ 76 biến của P1 sang panel Chicago (`reports/p1_feature_mapping.md`).
- Biến `hist_mean` (số vụ trung bình mỗi tuần của ô trên mọi tuần trước), tính lúc nạp panel, không cần dựng lại panel.
- Ablation theo nhóm biến cho XGBoost đã tinh chỉnh, notebook Kaggle `e1_ablation` chạy GPU.
- Panel v2 (theo phụ lục A của P1 và kết quả ablation):
  - lịch sử crime: `lag_{1,2,3,4,8,12,26,52}w`, `ring1_` cùng 8 cửa sổ đó, `ring2_{1,2,4}w`, và `hist_mean` (số vụ trung bình mỗi tuần từ đầu 2014 đến trước tuần dự báo); cửa sổ cấu hình riêng cho từng vòng ô;
  - POI hạ tầng OSM thêm trạm xăng, trạm cứu hoả, bệnh viện, thư viện, công sở (`dist_`, `cnt_`) và `dist_motorway` (khoảng cách tới đường cao tốc, đường được rải điểm mỗi 50 m);
  - thời tiết thêm `dew_point_c`, `pressure_hpa` (áp suất mực nước biển) và `wind_ms` từ GSOD.
  - Kaggle Dataset version 2: panel dựng từ commit `952b5e5` (sha256 `1dfdbf38…`), 78 biến.
- Tinh chỉnh lại trên panel v2 với study mới; notebook `e1_tuning` chạy cả baseline trên cùng panel trước khi bootstrap.
- E2: EBM (`e2_ebm`, notebook CPU), NAM-ExU, NAM-MLP và NA2M trên các cặp của EBM (`e2_nam`, notebook GPU), bootstrap so với E1.
- Purify các term cặp của NA2M; tinh chỉnh NAM-MLP và NAM-ExU bằng Optuna (`e2_tuning`, notebook GPU); bảng shape function ghi bằng nén zstd.
- E3: KernelSHAP, LIME và ALE trên XGBoost và NAM-MLP, so với TreeSHAP và với đáp án chuẩn của NAM; đồng thuận, deletion/insertion, ổn định (`e3_xai`, notebook GPU).
- Báo cáo E3 `reports/e3_report.md` (`crime_xai.reports.xai_report`).
