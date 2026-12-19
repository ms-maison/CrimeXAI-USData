# Changelog

Lịch sử thay đổi của bảng đặc trưng (Kaggle Dataset) và pipeline.

## [Unreleased]

- Lưới 200 m (EPSG:26916), bảng ô × tuần 2015–2019 với 2014 làm lịch sử.
- Biến lịch sử crime: `lag_{1,2,4,8,52}w`, `ring{1,2}_{1,2,4}w`.
- Cột `n_events` (số vụ trong ô–tuần), dùng để tính hit rate và PAI.
- Nhóm địa điểm `dwelling` / `garage` / `yard`; biến mục tiêu chính chỉ gồm `dwelling`, file đầu ra đặt tên theo nhóm mục tiêu.
