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

Các chỉ số Dev dùng để chọn cấu hình mô hình. Module đánh giá dùng chung còn hỗ trợ `observed_macro_f1`, tính trên các nhãn xuất hiện trong tập đánh giá.

## 7. Kết quả trên tập Test chính thức

Đánh giá các mô hình đã lưu trên 893 mẫu PhoATIS Test. Macro-F1 dùng 27 nhãn trong hợp của Train và Test, với `zero_division=0`. Observed Macro-F1 dùng 21 nhãn có mặt trong Test. Có 4 mẫu Test mang nhãn chưa gặp trong Train.

| Mô hình | Tập huấn luyện | Accuracy | Macro-F1 | Observed Macro-F1 | Weighted-F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Majority (`flight`) | Original và Clean | 0.7010 | 0.0305 | 0.0392 | 0.5778 |
| NB | Original | 0.9059 | 0.4581 | 0.5890 | 0.8892 |
| NB | Clean | 0.9059 | 0.4583 | 0.5893 | 0.8894 |
| SVM-06 | Original | 0.9675 | 0.5742 | 0.7383 | 0.9646 |
| SVM-06 | Clean | 0.9675 | 0.5742 | 0.7383 | 0.9646 |
| ANN-07 | Original | 0.9586 | 0.5554 | 0.7141 | 0.9546 |
| ANN-07 | Clean | 0.9530 | 0.5360 | 0.6892 | 0.9453 |

SVM-06 đạt Accuracy và Macro-F1 cao nhất trên Test ở cả hai phiên bản Train. Xem [kết quả đầy đủ](results/evaluation/test_summary.csv) và [các cặp nhãn hay nhầm](results/evaluation/confusion_pairs.csv).

## 8. Kiểm tra rò rỉ dữ liệu và trùng lặp giữa các tập

Từ vựng và trọng số IDF của cả sáu cấu hình khớp chính xác khi fit lại chỉ trên Train tương ứng. Mã dùng Dev để chọn cấu hình và checkpoint, rồi dùng Test để đánh giá mô hình đã lưu. Kiểm tra trùng lặp câu sử dụng chuẩn hóa Unicode NFC, chữ thường và khoảng trắng.

| Cặp tập | Câu khác nhau bị trùng | Số dòng trùng trong tập thứ hai |
| --- | ---: | ---: |
| Train ↔ Dev | 13 | 14/500 (2,80%) |
| Train ↔ Test | 11 | 13/893 (1,46%) |
| Dev ↔ Test | 5 | 6/893 (0,67%) |

Bản Clean chỉ làm sạch bên trong Train nên các số trên giống nhau ở Original và Clean. Cả sáu cấu hình đều dự đoán đúng 13 dòng Test trùng Train. Khi loại các dòng này, Accuracy giảm từ 0,05 đến 0,14 điểm phần trăm. Ngoài ra, 8 dòng Test khác câu nhưng có vector TF-IDF giống hệt một dòng Train. Kiểm tra này đo câu trùng chính xác và vector giống hệt nhau, chưa đo câu gần trùng hoặc diễn đạt lại.

Kết quả bổ sung trên 876 dòng Test không trùng câu với Train hoặc Dev. Macro-F1 vẫn dùng cùng 27 nhãn như Test chính thức.

| Mô hình | Tập huấn luyện | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: |
| NB | Original | 0.9041 | 0.4515 |
| NB | Clean | 0.9041 | 0.4517 |
| SVM-06 | Original | 0.9669 | 0.5742 |
| SVM-06 | Clean | 0.9669 | 0.5742 |
| ANN-07 | Original | 0.9578 | 0.5552 |
| ANN-07 | Clean | 0.9521 | 0.5359 |

SVM-06 cũng dẫn đầu trên 867 dòng Test còn lại sau khi loại các dòng có vector TF-IDF trùng với Train hoặc Dev.

```powershell
python -X utf8 -m src.evaluation.evaluate_all
python -m src.evaluation.error_analysis
python -m src.evaluation.leakage_audit
```

Audit cần dữ liệu PhoATIS và artifacts của cả sáu cấu hình. Kết quả công bố gồm [số liệu trùng lặp](results/evaluation/leakage_audit/split_overlap.csv), [kiểm tra artifacts](results/evaluation/leakage_audit/artifact_checks.csv) và [chỉ số trên từng tập con](results/evaluation/leakage_audit/test_subset_metrics.csv).

## Nguồn dữ liệu

Bộ dữ liệu PhoATIS được cung cấp tại
[VinAIResearch/JointIDSF](https://github.com/VinAIResearch/JointIDSF).

Trích dẫn công trình gốc:

Dao, M. H., Truong, T. H., & Nguyen, D. Q. (2021).
*Intent Detection and Slot Filling for Vietnamese*.
INTERSPEECH 2021.

