# Quy ước phát triển

## 1. Môi trường

- Python 3.11. Quản lý môi trường bằng `uv` (`make install`).
- Phụ thuộc khai báo trong `pyproject.toml`. Thêm thư viện thì cập nhật file này, không `pip install` lẻ.
- Trên Kaggle: `pip install git+https://github.com/ms-maison/CrimeXAI-USData` rồi gọi `python -m crime_xai...`.

## 2. Kiến trúc

- **Toàn bộ logic nằm trong `src/crime_xai/`.** Notebook trong `kaggle/` chỉ cài package, gọi CLI và lưu kết quả.
- **Tách tính toán khỏi I/O.** Các hàm trong `features/`, `models/`, `xai/`, `eval/` nhận array hoặc DataFrame và trả về kết quả; không đọc/ghi file, không gọi mạng. Việc đọc/ghi chỉ nằm trong `run()` / `main()` và `ingest/`.
- **Không hard-code** năm, đường dẫn, siêu tham số. Đưa vào `configs/*.yaml` và đọc qua `crime_xai.config`.
- Mỗi module có thể chạy được dùng `main()` với `argparse`, gọi bằng `python -m crime_xai.<module>`.

## 3. Phong cách code

| Hạng mục | Quy ước |
|---|---|
| Định dạng | `black`, độ dài dòng 100 |
| Lint | `ruff` (cấu hình trong `pyproject.toml`), không để lại cảnh báo |
| Kiểu | Type hint cho mọi hàm public; `from __future__ import annotations` ở đầu file |
| Đặt tên | `snake_case` cho hàm/biến, `PascalCase` cho class, `UPPER_CASE` cho hằng số. Tên biến đặc trưng: `lag_{k}w`, `ring{d}_{k}w`, … |
| Ngôn ngữ | Tên, comment, docstring, commit message: tiếng Anh. README, CONTRIBUTING, báo cáo: tiếng Việt |
| Array | Quy ước shape `(n_cells, n_weeks)` cho bảng ô × tuần, `(n_samples, n_features)` cho ma trận đặc trưng. Dữ liệu lớn dùng `float32` / `int16` |
| Ngẫu nhiên | Hàm có yếu tố ngẫu nhiên nhận `seed: int` hoặc `rng: np.random.Generator`. Không dùng `np.random.seed` toàn cục |
| Log | Dùng `logging.getLogger(__name__)`. Không `print` trong thư viện |
| Cấu hình | `@dataclass(frozen=True)` cho cấu hình và đối tượng bất biến |

### Comment và docstring

Chỉ viết khi code **không tự nói được**:

- lý do của một lựa chọn (vd. vì sao tải thêm một năm lịch sử);
- ràng buộc không hiển nhiên (vd. biến tại tuần `t` chỉ dùng dữ liệu trước `t`; hàng 0 của lưới là mép phía nam);
- công thức hoặc quy ước lấy từ bài báo.

Không comment lặp lại nội dung code, không để code bị comment-out, không để TODO không kèm issue. Docstring một dòng cho hàm public khi tên hàm chưa đủ rõ; ghi shape nếu hàm nhận/trả array.

## 4. Quy tắc kiểm thử

Chạy `make check` (ruff + black + pytest) trước mỗi commit.

1. **Unit test không dùng mạng, GPU hay dữ liệu thật.** Dùng dữ liệu tổng hợp nhỏ tạo trong test hoặc fixture (`tests/conftest.py`). Test cần mạng đánh dấu `@pytest.mark.network`, test cần GPU đánh dấu `@pytest.mark.gpu`; cả hai mặc định bị bỏ qua (`make test-network` để chạy).
2. **Chống rò rỉ thời gian (bắt buộc).** Mọi biến phụ thuộc thời gian phải có:
   - *test nhiễu tương lai:* thay đổi dữ liệu từ tuần `t` trở đi không làm đổi giá trị biến ở các tuần `≤ t`;
   - *test độ nhạy:* thay đổi tuần `t − 1` thì biến ở tuần `t` thay đổi, để test trên không đúng một cách vô nghĩa.
3. **Chia dữ liệu:** train/val/test không giao nhau, đúng thứ tự thời gian; tinh chỉnh chỉ dùng time-series split.
4. **So với cách tính ngây thơ.** Hàm vector hóa (cumsum, einsum, …) phải được so với vòng lặp đơn giản trên dữ liệu ngẫu nhiên nhỏ.
5. **Mô hình:** test shape đầu ra; test overfit được một batch nhỏ; với NAM, test `logit == bias + Σ contrib`.
6. **XAI:** với NAM, SHAP chính xác của biến `i` là `f_i(x_i) − E[f_i(X_i)]`; test KernelSHAP/LIME trên NAM bằng đáp án này trong sai số cho phép.
7. **Metric** (hit rate, PAI, ECE, …): kiểm bằng ví dụ tính tay.
8. **Sửa lỗi:** viết test tái hiện lỗi trước, sau đó mới sửa.
9. **Số thực:** dùng `np.testing.assert_allclose` / `pytest.approx` với sai số ghi rõ; seed cố định.
10. **Đặt tên:** `test_<đơn vị>_<hành vi mong đợi>`, một hành vi một test; dùng `pytest.mark.parametrize` cho các trường hợp biên.
11. **Coverage:** mục tiêu ≥ 80% cho `features/`, `eval/`, `xai/` (`make coverage`).

## 5. Dữ liệu và thí nghiệm

- Không commit dữ liệu (`data/`), checkpoint, PDF bài báo, khóa API (`kaggle.json`, `.env`).
- `data/raw` là bất biến; `data/interim` là dữ liệu đã làm sạch; `data/processed` là bảng đặc trưng.
- Bảng đặc trưng upload lên Kaggle Dataset với tên file cố định (`panel_dwelling.parquet`, `manifest.json`); phiên bản do Kaggle quản lý. Mỗi lần đổi biến: dựng lại từ một commit sạch, sinh lại báo cáo, tạo version mới bằng `python -m crime_xai.kaggle_dataset --message ...` và ghi vào `CHANGELOG.md`.
- Mỗi thí nghiệm ghi `experiments/results/<exp_id>.json` gồm: metric, config, hash của dataset, git commit, seed, phiên bản thư viện.

## 6. Git

- `main` luôn chạy được và pass test. Làm việc trên nhánh `feat/<tên>`, `fix/<tên>`, `exp/<tên>`.
- Commit theo [Conventional Commits](https://www.conventionalcommits.org/):

  | Loại | Dùng khi |
  |---|---|
  | `feat` | thêm chức năng |
  | `fix` | sửa lỗi |
  | `test` | thêm/sửa test |
  | `refactor` | đổi cấu trúc, không đổi hành vi |
  | `perf` | tối ưu tốc độ/bộ nhớ |
  | `docs` | tài liệu |
  | `chore` | cấu hình, công cụ, phụ thuộc |
  | `exp` | cấu hình hoặc kết quả thí nghiệm |

  Ví dụ: `feat(features): add near-repeat ring counts`. Dòng tiêu đề ≤ 72 ký tự, thể mệnh lệnh, không dấu chấm cuối. Phần thân (nếu có) giải thích *tại sao*.
- Mỗi commit là một thay đổi logic, nhỏ và tự đứng được.
