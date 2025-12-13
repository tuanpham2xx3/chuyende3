# Hướng Dẫn Chạy và Nghiên Cứu Dự Án

## 📋 Mục Lục
1. [Cài Đặt](#cài-đặt)
2. [Chạy Dự Án Cơ Bản](#chạy-dự-án-cơ-bản)
3. [Nghiên Cứu và Thử Nghiệm](#nghiên-cứu-và-thử-nghiệm)
4. [Các Tham Số Quan Trọng](#các-tham-số-quan-trọng)
5. [Phân Tích Kết Quả](#phân-tích-kết-quả)

---

## 🔧 Cài Đặt

### Bước 1: Cài đặt Python packages
```bash
cd "Hybrid approach"
pip install -r requirements.txt
```

### Bước 2: Kiểm tra dữ liệu
Đảm bảo các file CSV có trong thư mục:
- `ratings.csv` (100,838 dòng)
- `movies.csv` (9,744 dòng)
- `tags.csv` (3,685 dòng)

---

## 🚀 Chạy Dự Án Cơ Bản

### Cách 1: Chạy trực tiếp
```bash
python app.py
```

### Cách 2: Sử dụng script tương tác
```bash
python interactive_research.py
```

---

## 🔬 Nghiên Cứu và Thử Nghiệm

### 1. Thử nghiệm với các User khác nhau

**Mục đích:** Xem cách hệ thống gợi ý khác nhau cho từng user

```python
# Trong Python shell hoặc Jupyter notebook
from app import hybrid_recommend, explain_hybrid_recommendations
import pandas as pd

ratings = pd.read_csv('ratings.csv')

# Thử với user có nhiều ratings
user_ids = [1, 10, 50, 100, 200]
for user_id in user_ids:
    if user_id in ratings['userId'].unique():
        recommendations = hybrid_recommend(user_id, top_n=5)
        print(f"\n=== User {user_id} ===")
        for title, score, _ in recommendations:
            print(f"{title}: {score:.2f}")
```

### 2. Thử nghiệm với tham số Alpha (α)

**Mục đích:** Tìm tỷ lệ tối ưu giữa Collaborative Filtering và Content-Based

**Alpha (α) có ý nghĩa:**
- `α = 1.0`: Chỉ dùng Collaborative Filtering
- `α = 0.0`: Chỉ dùng Content-Based Filtering
- `α = 0.7`: 70% CF + 30% Content-Based (mặc định)

```python
# So sánh kết quả với các alpha khác nhau
alphas = [0.0, 0.3, 0.5, 0.7, 1.0]
user_id = 1

for alpha in alphas:
    recommendations = hybrid_recommend(user_id, top_n=5, alpha=alpha)
    print(f"\n=== Alpha = {alpha} ===")
    for title, score, _ in recommendations:
        print(f"{title}: {score:.2f}")
```

### 3. Thử nghiệm với số lượng gợi ý (top_n)

**Mục đích:** Xem độ đa dạng của gợi ý khi tăng số lượng

```python
# So sánh top 5, 10, 20 recommendations
for top_n in [5, 10, 20]:
    recommendations = hybrid_recommend(user_id=1, top_n=top_n)
    print(f"\n=== Top {top_n} Recommendations ===")
    for i, (title, score, _) in enumerate(recommendations, 1):
        print(f"{i}. {title}: {score:.2f}")
```

### 4. Phân tích độ chính xác của model

**Mục đích:** Đánh giá hiệu suất của model

```python
from surprise import accuracy
from surprise.model_selection import train_test_split
from surprise import Dataset, Reader, SVD

# Load và split data
reader = Reader(rating_scale=(0.5, 5.0))
data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)
trainset, testset = train_test_split(data, test_size=0.25, random_state=42)

# Train model
model = SVD()
model.fit(trainset)

# Test predictions
predictions = model.test(testset)

# Tính các metrics
rmse = accuracy.rmse(predictions)
mae = accuracy.mae(predictions)

print(f"RMSE: {rmse}")
print(f"MAE: {mae}")
```

### 5. Phân tích Decision Tree

**Mục đích:** Hiểu các quy tắc mà model sử dụng

```python
from app import decision_tree_explanation, tree_model, vectorizer

# Xem decision tree cho một phim cụ thể
movie_id = 1  # Thay đổi movie_id để xem các phim khác
decision_tree_explanation(movie_id, tree_model, vectorizer)
```

### 6. So sánh Collaborative vs Content-Based

**Mục đích:** Hiểu sự khác biệt giữa 2 phương pháp

```python
# So sánh kết quả
user_id = 1

# Chỉ Collaborative Filtering
cf_only = hybrid_recommend(user_id, top_n=5, alpha=1.0)

# Chỉ Content-Based
cb_only = hybrid_recommend(user_id, top_n=5, alpha=0.0)

# Hybrid
hybrid = hybrid_recommend(user_id, top_n=5, alpha=0.7)

print("=== CF Only ===")
for title, score, _ in cf_only:
    print(f"{title}: {score:.2f}")

print("\n=== Content-Based Only ===")
for title, score, _ in cb_only:
    print(f"{title}: {score:.2f}")

print("\n=== Hybrid (α=0.7) ===")
for title, score, _ in hybrid:
    print(f"{title}: {score:.2f}")
```

---

## 📊 Các Tham Số Quan Trọng

### 1. Alpha (α) - Trọng số Hybrid
- **Giá trị:** 0.0 - 1.0
- **Mặc định:** 0.7
- **Ý nghĩa:** Cân bằng giữa Collaborative Filtering và Content-Based
- **Nghiên cứu:** Thử các giá trị khác nhau để tìm tối ưu

### 2. Top N - Số lượng gợi ý
- **Giá trị:** Số nguyên dương
- **Mặc định:** 5
- **Ý nghĩa:** Số phim được gợi ý
- **Nghiên cứu:** Tăng để xem độ đa dạng

### 3. Max Depth của Decision Tree
- **Vị trí:** Dòng 136 trong `app.py`
- **Mặc định:** 3
- **Ý nghĩa:** Độ sâu của cây quyết định
- **Nghiên cứu:** Tăng để có quy tắc phức tạp hơn

### 4. Test Size
- **Vị trí:** Dòng 27 trong `app.py`
- **Mặc định:** 0.25 (25%)
- **Ý nghĩa:** Tỷ lệ dữ liệu test
- **Nghiên cứu:** Thay đổi để cross-validation

---

## 📈 Phân Tích Kết Quả

### 1. Đánh giá chất lượng gợi ý
- Xem các phim được gợi ý có phù hợp không
- So sánh với phim user đã đánh giá cao
- Kiểm tra độ đa dạng của genres

### 2. Phân tích Explanation
- Xem phần nào (CF hay Content-Based) đóng góp nhiều hơn
- Kiểm tra Decision Tree rules có hợp lý không
- So sánh explanation giữa các user khác nhau

### 3. Metrics để theo dõi
- **RMSE/MAE:** Độ chính xác dự đoán rating
- **Coverage:** Tỷ lệ phim có thể được gợi ý
- **Diversity:** Độ đa dạng của gợi ý
- **Novelty:** Độ mới lạ của gợi ý

---

## 💡 Câu Hỏi Nghiên Cứu

1. **Alpha tối ưu là bao nhiêu?**
   - Thử nghiệm với nhiều giá trị alpha
   - Đo metrics cho mỗi giá trị
   - Vẽ đồ thị để tìm điểm tối ưu

2. **User nào được gợi ý tốt nhất?**
   - Phân tích user có nhiều ratings
   - So sánh với user có ít ratings (cold-start problem)

3. **Content-Based hay Collaborative tốt hơn?**
   - So sánh kết quả khi alpha = 0 vs alpha = 1
   - Phân tích từng trường hợp cụ thể

4. **Decision Tree giải thích như thế nào?**
   - Xem các features quan trọng nhất
   - Phân tích quy tắc cho từng genre

---

## 🔍 Tips Nghiên Cứu

1. **Sử dụng Jupyter Notebook** để dễ dàng thử nghiệm
2. **Lưu kết quả** vào file để so sánh
3. **Visualize** kết quả bằng matplotlib/seaborn
4. **Document** các phát hiện của bạn
5. **Thử với nhiều user** để có kết quả tổng quát

---

## 📝 Ví Dụ Nghiên Cứu Hoàn Chỉnh

Xem file `example_research.py` để có ví dụ code nghiên cứu đầy đủ.

