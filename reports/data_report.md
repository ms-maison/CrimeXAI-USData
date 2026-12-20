# Báo cáo dữ liệu

Panel `panel_dwelling.parquet`, phiên bản code `952b5e5`, dựng lúc 2026-12-20T06:14:05+00:00 (UTC). Sinh bằng `python -m crime_xai.reports.data_report`.

## 1. Tổng quan

- Biến mục tiêu: có ít nhất một vụ trộm nhà ở (nhóm `dwelling`) trong ô–tuần.
- Lưới 200 m (EPSG:26916): giữ 10.470 / 15.600 ô có ít nhất 5% diện tích là đất ở.
- Tuần thứ Hai–Chủ nhật từ 2015-01-05 đến 2019-12-23; 2.722.200 dòng ô–tuần.
- 78 biến đầu vào trong 7 nhóm, cộng `city_share` dùng cho phân tích độ nhạy.

| Nhóm | Số biến |
|---|---|
| Lịch sử crime | 20 |
| Sử dụng đất | 11 |
| Thời gian, thời tiết | 8 |
| Kinh tế–xã hội (ACS) | 6 |
| POI hạ tầng (OSM) | 23 |
| Cơ sở kinh doanh (giấy phép) | 8 |
| Hình thái đô thị (SLD) | 2 |

## 2. Biến mục tiêu

| Split | Tuần | Số vụ | Ô–tuần dương | Tỷ lệ dương (%) | Ô–tuần ≥ 2 vụ |
|---|---|---|---|---|---|
| train | 156 | 25.848 | 24.618 | 1,51 | 1.117 |
| val | 53 | 7.549 | 7.247 | 1,31 | 276 |
| test | 51 | 6.071 | 5.864 | 1,10 | 189 |

| Năm | Số vụ | Tỷ lệ dương (%) |
|---|---|---|
| 2015 | 8.677 | 1,52 |
| 2016 | 9.034 | 1,57 |
| 2017 | 8.137 | 1,43 |
| 2018 | 7.549 | 1,31 |
| 2019 | 6.071 | 1,10 |

![Tỷ lệ dương theo tuần](figures/weekly_positive_rate.png)

Tỷ lệ dương giảm dần qua các năm, nên ngưỡng chọn trên val có thể cần hiệu chỉnh lại khi áp dụng cho test. Hit rate và PAI ở top k% không phụ thuộc trực tiếp vào mức này.

Mức tập trung không gian của các vụ trong train:

| Nhóm ô | % số vụ |
|---|---|
| 1% ô nhiều vụ nhất | 8,86 |
| 5% ô nhiều vụ nhất | 26,17 |
| 10% ô nhiều vụ nhất | 40,38 |
| 20% ô nhiều vụ nhất | 60,01 |

![Bản đồ số vụ trong train](figures/train_events_map.png)

## 3. Độ nhất quán của `location_description`

Tỷ lệ (%) trên toàn bộ vụ trộm của từng nhãn dùng để xác định nhóm địa điểm. Nhãn kiểu mới (dạng `RESIDENCE - ...`) đã xuất hiện lẻ tẻ trước 2020 và được gộp cùng nhãn kiểu cũ trong `configs/data.yaml`, nên định nghĩa mỗi nhóm không đổi giữa các năm.

| Nhóm | Nhãn | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 |
|---|---|---|---|---|---|---|---|
| dwelling | RESIDENCE | 33,88 | 31,98 | 32,35 | 32,07 | 32,29 | 30,56 |
| dwelling | APARTMENT | 36,06 | 34,22 | 30,96 | 30,45 | 31,01 | 33,80 |
| dwelling | CHA APARTMENT | 0,34 | 0,49 | 0,46 | 0,42 | 0,41 | 0,33 |
| dwelling | RESIDENCE PORCH/HALLWAY | 0,32 | 0,44 | 0,42 | 0,57 | 0,47 | 0,65 |
| dwelling | RESIDENCE - PORCH / HALLWAY | 0,00 | 0,00 | 0,00 | 0,02 | 0,03 | 0,07 |
| garage | RESIDENCE-GARAGE | 14,16 | 15,64 | 17,74 | 16,96 | 16,28 | 14,27 |
| garage | RESIDENCE - GARAGE | 0,01 | 0,04 | 0,06 | 0,05 | 0,11 | 0,25 |
| yard | RESIDENTIAL YARD (FRONT/BACK) | 0,10 | 0,17 | 0,27 | 0,21 | 0,26 | 0,26 |
| yard | RESIDENCE - YARD (FRONT / BACK) | 0,00 | 0,00 | 0,00 | 0,02 | 0,01 | 0,00 |

Nhãn có vẻ liên quan đến nhà ở nhưng không thuộc nhóm nào (%):

| Nhãn | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 |
|---|---|---|---|---|---|---|
| DRIVEWAY - RESIDENTIAL | 0,02 | 0,03 | 0,01 | 0,01 | 0,02 | 0,03 |
| COLLEGE/UNIVERSITY RESIDENCE HALL | 0,01 | 0,00 | 0,01 | 0,01 | 0,01 | 0,00 |

## 4. Dữ liệu thiếu và cách xử lý

| Mục | Số lượng |
|---|---|
| Vụ trộm nhà ở không có toạ độ (bị loại) | 137 |
| Vụ 2015–2019 rơi vào ô bị loại hoặc ngoài lưới | 531 |
| Ô được giữ phải lấy `median_income` từ ô lân cận | 134 |
| Ô được giữ phải lấy `intersection_density` từ ô lân cận | 0 |
| Ô được giữ phải lấy `landuse_mix` từ ô lân cận | 0 |
| Giá trị trống còn lại trong panel | 0 |

Build dừng nếu panel còn giá trị trống, nên mô hình không nhận NaN.

## 5. Phân bố biến (train)

Tính trên 1.633.320 dòng ô–tuần của train.

### Lịch sử crime

| Biến | Trung bình | Độ lệch chuẩn | Min | Trung vị | P99 | Max | % bằng 0 |
|---|---|---|---|---|---|---|---|
| lag_1w | 0,02 | 0,13 | 0,00 | 0,00 | 1,00 | 5,00 | 98,49 |
| lag_2w | 0,03 | 0,19 | 0,00 | 0,00 | 1,00 | 8,00 | 97,05 |
| lag_3w | 0,05 | 0,24 | 0,00 | 0,00 | 1,00 | 8,00 | 95,67 |
| lag_4w | 0,06 | 0,28 | 0,00 | 0,00 | 1,00 | 8,00 | 94,35 |
| lag_8w | 0,13 | 0,41 | 0,00 | 0,00 | 2,00 | 11,00 | 89,43 |
| lag_12w | 0,19 | 0,53 | 0,00 | 0,00 | 2,00 | 13,00 | 85,04 |
| lag_26w | 0,42 | 0,88 | 0,00 | 0,00 | 4,00 | 19,00 | 72,39 |
| lag_52w | 0,86 | 1,45 | 0,00 | 0,00 | 6,00 | 29,00 | 56,06 |
| ring1_1w | 0,12 | 0,38 | 0,00 | 0,00 | 2,00 | 14,00 | 89,73 |
| ring1_2w | 0,24 | 0,57 | 0,00 | 0,00 | 2,00 | 22,00 | 81,41 |
| ring1_3w | 0,36 | 0,74 | 0,00 | 0,00 | 3,00 | 25,00 | 74,41 |
| ring1_4w | 0,48 | 0,89 | 0,00 | 0,00 | 4,00 | 26,00 | 68,40 |
| ring1_8w | 0,96 | 1,45 | 0,00 | 0,00 | 6,00 | 37,00 | 50,89 |
| ring1_12w | 1,44 | 1,97 | 0,00 | 1,00 | 9,00 | 43,00 | 39,59 |
| ring1_26w | 3,16 | 3,67 | 0,00 | 2,00 | 17,00 | 74,00 | 19,94 |
| ring1_52w | 6,45 | 6,75 | 0,00 | 5,00 | 32,00 | 121,00 | 8,52 |
| ring2_1w | 0,22 | 0,53 | 0,00 | 0,00 | 2,00 | 12,00 | 82,17 |
| ring2_2w | 0,44 | 0,82 | 0,00 | 0,00 | 4,00 | 18,00 | 69,46 |
| ring2_4w | 0,89 | 1,31 | 0,00 | 0,00 | 6,00 | 23,00 | 52,23 |
| hist_mean | 0,02 | 0,02 | 0,00 | 0,01 | 0,11 | 0,42 | 34,16 |

### Sử dụng đất

| Biến | Trung bình | Độ lệch chuẩn | Min | Trung vị | P99 | Max | % bằng 0 |
|---|---|---|---|---|---|---|---|
| lu_res_single | 0,28 | 0,22 | 0,00 | 0,23 | 0,76 | 1,00 | 5,00 |
| lu_res_multi | 0,17 | 0,16 | 0,00 | 0,12 | 0,63 | 1,00 | 15,44 |
| lu_mixed_use | 0,05 | 0,09 | 0,00 | 0,00 | 0,37 | 0,67 | 48,16 |
| lu_commercial | 0,01 | 0,05 | 0,00 | 0,00 | 0,25 | 0,89 | 92,72 |
| lu_institutional | 0,05 | 0,11 | 0,00 | 0,00 | 0,53 | 0,85 | 55,33 |
| lu_industrial | 0,02 | 0,08 | 0,00 | 0,00 | 0,45 | 0,86 | 83,04 |
| lu_transport_utility | 0,04 | 0,10 | 0,00 | 0,00 | 0,51 | 0,85 | 65,64 |
| lu_open_space | 0,03 | 0,10 | 0,00 | 0,00 | 0,61 | 0,91 | 83,06 |
| lu_vacant | 0,04 | 0,08 | 0,00 | 0,00 | 0,38 | 0,71 | 50,40 |
| lu_water | 0,00 | 0,02 | 0,00 | 0,00 | 0,00 | 0,73 | 99,07 |
| lu_street_row | 0,30 | 0,08 | 0,00 | 0,32 | 0,48 | 0,83 | 0,58 |

### Thời gian, thời tiết

| Biến | Trung bình | Độ lệch chuẩn | Min | Trung vị | P99 | Max | % bằng 0 |
|---|---|---|---|---|---|---|---|
| week_of_year | 26,83 | 15,02 | 1,00 | 27,00 | 52,00 | 53,00 | 0,00 |
| holiday | 0,19 | 0,39 | 0,00 | 0,00 | 1,00 | 1,00 | 81,41 |
| temp_c | 11,10 | 10,31 | -14,03 | 12,33 | 25,90 | 26,61 | 0,00 |
| rh | 66,59 | 8,62 | 43,45 | 67,17 | 84,90 | 90,44 | 0,00 |
| dew_point_c | 4,83 | 9,64 | -19,08 | 4,85 | 19,72 | 20,79 | 0,00 |
| pressure_hpa | 1.017 | 4,51 | 1.008 | 1.016 | 1.030 | 1.032 | 0,00 |
| wind_ms | 4,40 | 0,90 | 2,62 | 4,41 | 6,47 | 6,83 | 0,00 |
| prcp_mm | 19,26 | 23,36 | 0,00 | 11,25 | 115,60 | 151,40 | 10,26 |

### Kinh tế–xã hội (ACS)

| Biến | Trung bình | Độ lệch chuẩn | Min | Trung vị | P99 | Max | % bằng 0 |
|---|---|---|---|---|---|---|---|
| pop_density | 5.833 | 4.251 | 91,70 | 4.801 | 22.395 | 51.904 | 0,00 |
| median_income | 62.842 | 34.375 | 8.865 | 55.323 | 170.068 | 229.060 | 0,00 |
| unemployment | 0,10 | 0,09 | 0,00 | 0,08 | 0,42 | 0,68 | 3,30 |
| renter_share | 0,47 | 0,24 | 0,00 | 0,49 | 0,96 | 1,00 | 1,02 |
| vacancy | 0,12 | 0,09 | 0,00 | 0,10 | 0,42 | 0,64 | 6,06 |
| diversity | 0,35 | 0,21 | 0,00 | 0,37 | 0,73 | 0,79 | 2,25 |

### POI hạ tầng (OSM)

| Biến | Trung bình | Độ lệch chuẩn | Min | Trung vị | P99 | Max | % bằng 0 |
|---|---|---|---|---|---|---|---|
| dist_bank_atm | 1.058 | 735,89 | 3,99 | 885,10 | 3.386 | 4.687 | 0,00 |
| cnt_bank_atm | 0,29 | 0,80 | 0,00 | 0,00 | 4,00 | 18,00 | 82,23 |
| dist_school | 329,30 | 180,97 | 2,38 | 304,20 | 844,36 | 1.738 | 0,00 |
| cnt_school | 1,28 | 1,27 | 0,00 | 1,00 | 5,00 | 9,00 | 31,01 |
| dist_hotel | 2.103 | 1.354 | 8,04 | 1.903 | 6.214 | 10.219 | 0,00 |
| cnt_hotel | 0,15 | 1,21 | 0,00 | 0,00 | 3,00 | 34,00 | 94,53 |
| dist_rail_station | 1.103 | 760,44 | 17,89 | 907,01 | 3.358 | 4.617 | 0,00 |
| cnt_rail_station | 0,18 | 0,44 | 0,00 | 0,00 | 2,00 | 7,00 | 84,17 |
| dist_bus_stop | 261,53 | 275,17 | 1,07 | 184,81 | 1.516 | 2.124 | 0,00 |
| cnt_bus_stop | 7,98 | 5,83 | 0,00 | 8,00 | 25,00 | 38,00 | 15,88 |
| dist_police | 1.885 | 1.097 | 5,41 | 1.728 | 6.433 | 7.772 | 0,00 |
| cnt_police | 0,03 | 0,17 | 0,00 | 0,00 | 1,00 | 2,00 | 97,03 |
| dist_fuel | 650,28 | 430,06 | 6,81 | 578,20 | 2.174 | 4.590 | 0,00 |
| cnt_fuel | 0,37 | 0,66 | 0,00 | 0,00 | 3,00 | 5,00 | 71,35 |
| dist_fire_station | 977,21 | 440,27 | 7,30 | 961,82 | 2.084 | 2.588 | 0,00 |
| cnt_fire_station | 0,10 | 0,31 | 0,00 | 0,00 | 1,00 | 2,00 | 90,31 |
| dist_hospital | 2.198 | 1.482 | 17,95 | 1.906 | 7.990 | 9.234 | 0,00 |
| cnt_hospital | 0,04 | 0,22 | 0,00 | 0,00 | 1,00 | 3,00 | 96,70 |
| dist_library | 1.057 | 497,96 | 8,04 | 1.022 | 2.326 | 2.909 | 0,00 |
| cnt_library | 0,09 | 0,30 | 0,00 | 0,00 | 1,00 | 2,00 | 90,99 |
| dist_public_building | 1.383 | 783,34 | 5,61 | 1.268 | 3.736 | 4.324 | 0,00 |
| cnt_public_building | 0,08 | 0,30 | 0,00 | 0,00 | 1,00 | 4,00 | 92,82 |
| dist_motorway | 2.128 | 1.671 | 1,28 | 1.704 | 6.998 | 7.872 | 0,00 |

### Cơ sở kinh doanh (giấy phép)

| Biến | Trung bình | Độ lệch chuẩn | Min | Trung vị | P99 | Max | % bằng 0 |
|---|---|---|---|---|---|---|---|
| dist_bar | 628,00 | 483,63 | 5,25 | 498,54 | 2.121 | 3.948 | 0,00 |
| cnt_bar | 0,93 | 1,89 | 0,00 | 0,00 | 9,00 | 32,00 | 60,30 |
| dist_liquor_store | 449,93 | 313,83 | 4,24 | 377,00 | 1.550 | 2.490 | 0,00 |
| cnt_liquor_store | 1,14 | 1,65 | 0,00 | 1,00 | 7,00 | 20,00 | 46,58 |
| dist_food | 226,86 | 167,34 | 0,89 | 188,56 | 761,58 | 1.441 | 0,00 |
| cnt_food | 11,06 | 16,73 | 0,00 | 6,00 | 75,00 | 275,00 | 13,39 |
| dist_shop | 359,05 | 280,81 | 2,14 | 300,28 | 1.377 | 3.065 | 0,00 |
| cnt_shop | 4,00 | 7,85 | 0,00 | 2,00 | 32,00 | 178,00 | 33,53 |

### Hình thái đô thị (SLD)

| Biến | Trung bình | Độ lệch chuẩn | Min | Trung vị | P99 | Max | % bằng 0 |
|---|---|---|---|---|---|---|---|
| intersection_density | 168,56 | 87,89 | 2,77 | 153,82 | 483,73 | 1.039 | 0,00 |
| landuse_mix | 0,43 | 0,20 | 0,00 | 0,43 | 0,86 | 1,00 | 0,56 |

### Cặp biến tương quan mạnh

Spearman |ρ| ≥ 0,8 trên mẫu ngẫu nhiên 200.000 dòng train. Các cặp `dist_` / `cnt_` cùng lớp tương quan âm là điều dự kiến.

| Biến 1 | Biến 2 | Spearman ρ |
|---|---|---|
| temp_c | dew_point_c | 0,98 |
| ring1_3w | ring1_4w | 0,88 |
| lag_3w | lag_4w | 0,88 |
| ring1_8w | ring1_12w | 0,87 |
| ring1_26w | ring1_52w | 0,87 |
| dist_liquor_store | cnt_liquor_store | -0,86 |
| dist_bar | cnt_bar | -0,85 |
| dist_shop | cnt_shop | -0,84 |
| ring1_2w | ring1_3w | 0,83 |
| lag_8w | lag_12w | 0,83 |
| lag_2w | lag_3w | 0,82 |
| cnt_food | cnt_shop | 0,81 |
| ring1_12w | ring1_26w | 0,80 |

## 6. Độ nhạy theo `city_share`

Ô biên có phần lớn diện tích ngoài thành phố được giữ trong panel. Bảng so sánh hai nhóm để có thể đánh giá lại trên `city_share ≥ 0.5` mà không dựng lại dữ liệu.

| city_share | Số ô train | Số ô val | Số ô test | Số vụ train | Số vụ val | Số vụ test | Tỷ lệ dương (%) train | Tỷ lệ dương (%) val | Tỷ lệ dương (%) test |
|---|---|---|---|---|---|---|---|---|---|
| < 0.5 | 134 | 134 | 134 | 33 | 9 | 8 | 0,16 | 0,11 | 0,12 |
| ≥ 0.5 | 10.336 | 10.336 | 10.336 | 25.815 | 7.540 | 6.063 | 1,52 | 1,32 | 1,11 |

## 7. Hạn chế đã biết

- POI từ OSM và giấy phép kinh doanh là bản chụp ngày 2018-01-01, dùng chung cho mọi năm; ACS 2015–2019 và SLD v3 cũng là số liệu tĩnh.
- Giấy phép kinh doanh chỉ có ở Chicago, nên `dist_*` của các lớp này có thể lớn hơn thực tế ở ô sát ranh giới.
- Thời tiết lấy đúng tuần dự báo (`lag_weeks: 0`), tức giả định có dự báo thời tiết chính xác cho tuần tới.
- Dữ liệu crime là số vụ được báo cáo; mức độ báo cáo có thể khác nhau giữa các khu vực.
