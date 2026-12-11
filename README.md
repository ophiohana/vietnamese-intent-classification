# Vietnamese Intent Classification

Phân loại intent tiếng Việt trong lĩnh vực hàng không trên PhoATIS bằng TF-IDF + Multinomial Naive Bayes, Linear SVM và Feed-forward ANN. Demo sử dụng Streamlit.

## 1. Tổng quan kỹ thuật

- **Công nghệ:** Python 3.11, scikit-learn, PyTorch, SciPy, pandas, joblib, Streamlit.
- **Dữ liệu:** PhoATIS (`syllable-level`), 24 intent trong train; Original/Clean: 4.478/4.273 mẫu; Dev: 500; Test: 893.
- **Tiền xử lý:** Chuẩn hóa Unicode NFC, chuyển chữ thường và chuẩn hóa khoảng trắng; tập Clean Train loại bỏ mẫu trùng và câu có nhãn mâu thuẫn.
- **Đặc trưng:** TF-IDF unigram + bigram, tối đa 5.000 đặc trưng, chỉ fit trên train.
- **Tiêu chí chọn mô hình:** Dev Macro-F1, với tập nhãn `train ∪ dev` và `zero_division=0`.

| Mô hình | Cấu hình được chọn |
| --- | --- |
| MultinomialNB | `alpha=0.01`, `fit_prior=True` |
| LinearSVC (SVM-06) | `C=0.5`, `class_weight="balanced"`, L2, squared hinge |
| ANN-07 | `5000 → 256 → 128 → 24`, ReLU, dropout `0.3`, Adam, LR `0.001`, weight decay `1e-4`, seed `42`, dừng sớm (patience `7`) |

## 2. Cấu trúc thư mục

```text
app.py                     # Điểm khởi chạy Streamlit
src/
├── data_loader.py
├── preprocess.py
├── feature_extraction.py
├── models/                # Huấn luyện và tuning NB, SVM, ANN
├── inference/             # Giao diện suy luận
├── evaluation/            # Chỉ số đánh giá dùng chung
└── experiments/           # Vẽ biểu đồ thực nghiệm
notebooks/                 # Khám phá dữ liệu (EDA)
results/                   # Chỉ số, lịch sử huấn luyện, biểu đồ
artifacts/                 # Model artifacts cục bộ (Git bỏ qua)
data/                      # Dữ liệu cục bộ và hướng dẫn cài đặt
tests/                     # Kiểm thử trích xuất đặc trưng và suy luận
requirements.txt
```

## 3. Cài đặt

Chạy tại thư mục gốc của repository (Windows PowerShell):

```powershell
git clone -b integration/final-demo https://github.com/ophiohana/vietnamese-intent-classification.git
cd vietnamese-intent-classification
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Tải PhoATIS từ [VinAIResearch/JointIDSF](https://github.com/VinAIResearch/JointIDSF). Sao chép thư mục `PhoATIS/syllable-level/` vào `data/PhoATIS/`. Mỗi thư mục `train`, `dev`, `test` phải có `seq.in` và `label`. Xem [data/README.md](data/README.md) để biết hướng dẫn chi tiết và điều kiện sử dụng dữ liệu.

## 4. Huấn luyện và lưu mô hình

Chỉ chạy khi chưa có model artifacts tương thích hoặc cần tái lập thực nghiệm:

```powershell
python -m src.models.naive_bayes.tune
python -m src.models.svm.tune --train-version both
python -m src.models.ann.tune --train-version both
```

Các tệp đầu ra cho hai phiên bản `original` và `clean`:

| Thư mục | Tệp |
| --- | --- |
| `artifacts/naive_bayes/` | `nb_original.joblib`, `nb_clean.joblib` |
| `artifacts/svm/` | `svm_original.joblib`, `svm_clean.joblib` |
| `artifacts/ann/tuned/{original,clean}/` | `model.pt`, `vectorizer.joblib`, `label_encoder.joblib` |

Huấn luyện lại có thể ghi đè artifacts và CSV kết quả. Dữ liệu và artifacts không được quản lý bằng Git. Chỉ sử dụng artifacts từ nguồn tin cậy và phiên bản thư viện tương thích. Kết quả ANN có thể khác nhau giữa các môi trường.

## 5. Suy luận và chạy demo

```powershell
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

Truy cập <http://localhost:8501>. Chọn mô hình (hoặc so sánh cả ba), phiên bản dữ liệu huấn luyện và Top-K (1–5). Demo chỉ cần artifacts đã lưu; bộ kiểm thử đầy đủ cần cả dữ liệu và artifacts.

```python
from src.inference.predict_nb import NBClassifier

clf = NBClassifier(train_version="original")
result = clf.predict("Giá vé máy bay đi Đà Nẵng là bao nhiêu?", top_k=3)
```

`SVMClassifier` và `ANNClassifier` cung cấp cùng giao diện `predict(sentence, top_k)` trong `predict_svm.py` và `predict_ann.py`. NB/ANN trả về `probability`; SVM trả về `score` (Decision Score, không phải xác suất). Không so sánh trực tiếp hai loại giá trị này. Các mô hình chỉ phân loại trong tập intent đã học (closed-set classification).

## 6. Kết quả trên tập Dev

| Mô hình | Tập huấn luyện | Accuracy | Macro-F1 | Weighted-F1 |
| --- | --- | ---: | ---: | ---: |
| NB | Original | 0.9260 | 0.4814 | 0.9148 |
| NB | Clean | 0.9260 | 0.4814 | 0.9148 |
| SVM-06 | Original | 0.9680 | 0.5337 | 0.9649 |
| SVM-06 | Clean | 0.9680 | 0.5337 | 0.9649 |
| ANN-07 | Original | 0.9700 | 0.5415 | 0.9672 |
| ANN-07 | Clean | 0.9700 | 0.5381 | 0.9658 |

Chi tiết kết quả: [NB](results/naive_bayes/tuning_results.csv) · [SVM](results/svm/best_results.csv) · [ANN](results/ann/tuning/tuning_results.csv) · [Độ ổn định ANN theo seed](results/ann/seed_evaluation/seed_summary.csv).

Các chỉ số trên được tính trên tập Dev, không phải kết quả Test cuối cùng. Module đánh giá dùng chung còn hỗ trợ `observed_macro_f1` (chỉ xét các nhãn xuất hiện trong tập đánh giá).


## Nguồn dữ liệu

Bộ dữ liệu PhoATIS được cung cấp tại
[VinAIResearch/JointIDSF](https://github.com/VinAIResearch/JointIDSF).

Trích dẫn công trình gốc:

Dao, M. H., Truong, T. H., & Nguyen, D. Q. (2021).
*Intent Detection and Slot Filling for Vietnamese*.
INTERSPEECH 2021.

