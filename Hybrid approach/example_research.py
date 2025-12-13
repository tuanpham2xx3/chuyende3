"""
Example Research Script
Ví dụ code để nghiên cứu và phân tích hệ thống gợi ý
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from app import hybrid_recommend, explain_hybrid_recommendations, tree_model, vectorizer
from surprise import accuracy
from surprise.model_selection import train_test_split
from surprise import Dataset, Reader, SVD
from collections import Counter

# Load data
ratings = pd.read_csv('ratings.csv')
movies = pd.read_csv('movies.csv')

# ============================================================================
# NGHIÊN CỨU 1: Tìm Alpha tối ưu
# ============================================================================

def find_optimal_alpha():
    """Tìm giá trị alpha tối ưu bằng cách so sánh RMSE"""
    print("="*70)
    print("NGHIÊN CỨU 1: Tìm Alpha tối ưu")
    print("="*70)
    
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)
    trainset, testset = train_test_split(data, test_size=0.25, random_state=42)
    
    # Train CF model
    cf_model = SVD()
    cf_model.fit(trainset)
    
    # Test với các alpha khác nhau
    alphas = np.arange(0.0, 1.1, 0.1)
    results = []
    
    for alpha in alphas:
        # Tính RMSE cho hybrid predictions
        errors = []
        for uid, iid, true_r in testset:
            cf_pred = cf_model.predict(uid, iid).est
            
            # Content-based prediction (simplified)
            # Trong thực tế cần tính content similarity
            content_pred = 3.0  # Placeholder
            
            hybrid_pred = alpha * cf_pred + (1 - alpha) * content_pred
            errors.append((true_r - hybrid_pred) ** 2)
        
        rmse = np.sqrt(np.mean(errors))
        results.append((alpha, rmse))
        print(f"Alpha = {alpha:.1f}: RMSE = {rmse:.4f}")
    
    # Tìm alpha tối ưu
    optimal_alpha = min(results, key=lambda x: x[1])[0]
    print(f"\n✅ Alpha tối ưu: {optimal_alpha:.1f}")
    
    return results

# ============================================================================
# NGHIÊN CỨU 2: Phân tích độ đa dạng của gợi ý
# ============================================================================

def analyze_diversity(user_id, top_n=20):
    """Phân tích độ đa dạng của gợi ý"""
    print("\n" + "="*70)
    print("NGHIÊN CỨU 2: Phân tích độ đa dạng gợi ý")
    print("="*70)
    
    recommendations = hybrid_recommend(user_id, top_n=top_n)
    
    # Lấy genres của các phim được gợi ý
    recommended_movie_ids = [movie_id for _, _, movie_id in recommendations]
    recommended_movies = movies[movies['movieId'].isin(recommended_movie_ids)]
    
    # Đếm genres
    all_genres = []
    for genres in recommended_movies['genres']:
        all_genres.extend(genres.split('|'))
    
    genre_counts = Counter(all_genres)
    
    print(f"\n📊 Phân bố Genres trong {top_n} gợi ý:")
    for genre, count in genre_counts.most_common():
        percentage = (count / len(recommended_movies)) * 100
        print(f"   {genre:<20}: {count:>3} phim ({percentage:>5.1f}%)")
    
    # Tính độ đa dạng (số genres unique / tổng số phim)
    diversity = len(genre_counts) / len(recommended_movies) if len(recommended_movies) > 0 else 0
    print(f"\n🎯 Độ đa dạng: {diversity:.3f} (càng cao càng đa dạng)")
    
    return genre_counts

# ============================================================================
# NGHIÊN CỨU 3: So sánh CF vs Content-Based vs Hybrid
# ============================================================================

def compare_methods(user_id, top_n=10):
    """So sánh 3 phương pháp: CF, Content-Based, và Hybrid"""
    print("\n" + "="*70)
    print("NGHIÊN CỨU 3: So sánh các phương pháp")
    print("="*70)
    
    methods = {
        "Collaborative Filtering": hybrid_recommend(user_id, top_n=top_n, alpha=1.0),
        "Content-Based": hybrid_recommend(user_id, top_n=top_n, alpha=0.0),
        "Hybrid (α=0.7)": hybrid_recommend(user_id, top_n=top_n, alpha=0.7)
    }
    
    for method_name, recommendations in methods.items():
        print(f"\n📌 {method_name}:")
        for i, (title, score, _) in enumerate(recommendations, 1):
            print(f"   {i:>2}. {title[:50]:<50} {score:.3f}")
    
    # So sánh overlap
    cf_titles = {title for title, _, _ in methods["Collaborative Filtering"]}
    cb_titles = {title for title, _, _ in methods["Content-Based"]}
    hybrid_titles = {title for title, _, _ in methods["Hybrid (α=0.7)"]}
    
    print("\n📊 Overlap Analysis:")
    print(f"   CF và Content-Based: {len(cf_titles & cb_titles)}/{top_n} phim trùng")
    print(f"   CF và Hybrid: {len(cf_titles & hybrid_titles)}/{top_n} phim trùng")
    print(f"   Content-Based và Hybrid: {len(cb_titles & hybrid_titles)}/{top_n} phim trùng")
    
    return methods

# ============================================================================
# NGHIÊN CỨU 4: Phân tích Cold-Start Problem
# ============================================================================

def analyze_cold_start():
    """Phân tích vấn đề Cold-Start (user mới hoặc phim mới)"""
    print("\n" + "="*70)
    print("NGHIÊN CỨU 4: Phân tích Cold-Start Problem")
    print("="*70)
    
    # Tìm user có ít ratings nhất
    user_rating_counts = ratings.groupby('userId').size()
    cold_start_user = user_rating_counts.idxmin()
    active_user = user_rating_counts.idxmax()
    
    print(f"\n❄️  Cold-Start User (ít ratings nhất): User {cold_start_user}")
    print(f"   Số ratings: {user_rating_counts[cold_start_user]}")
    
    print(f"\n🔥 Active User (nhiều ratings nhất): User {active_user}")
    print(f"   Số ratings: {user_rating_counts[active_user]}")
    
    # So sánh recommendations
    print("\n📊 So sánh gợi ý:")
    
    for user_id, label in [(cold_start_user, "Cold-Start"), (active_user, "Active")]:
        recommendations = hybrid_recommend(user_id, top_n=5)
        print(f"\n{label} User {user_id}:")
        for i, (title, score, _) in enumerate(recommendations, 1):
            print(f"   {i}. {title[:50]:<50} {score:.3f}")

# ============================================================================
# NGHIÊN CỨU 5: Phân tích Decision Tree Features
# ============================================================================

def analyze_decision_tree_features():
    """Phân tích các features quan trọng trong Decision Tree"""
    print("\n" + "="*70)
    print("NGHIÊN CỨU 5: Phân tích Decision Tree Features")
    print("="*70)
    
    # Lấy feature importance
    feature_names = vectorizer.get_feature_names_out()
    importances = tree_model.feature_importances_
    
    # Sắp xếp theo importance
    feature_importance = list(zip(feature_names, importances))
    feature_importance.sort(key=lambda x: x[1], reverse=True)
    
    print("\n🔝 Top 20 Features quan trọng nhất:")
    for i, (feature, importance) in enumerate(feature_importance[:20], 1):
        print(f"   {i:>2}. {feature:<30} Importance: {importance:.4f}")
    
    return feature_importance

# ============================================================================
# MAIN: Chạy tất cả nghiên cứu
# ============================================================================

if __name__ == "__main__":
    print("\n🚀 Bắt đầu nghiên cứu...")
    print("="*70)
    
    # Chọn một user để nghiên cứu
    test_user_id = 1
    
    # Chạy các nghiên cứu
    try:
        # Nghiên cứu 1: Tìm alpha tối ưu (có thể mất thời gian)
        # find_optimal_alpha()
        
        # Nghiên cứu 2: Phân tích độ đa dạng
        analyze_diversity(test_user_id, top_n=20)
        
        # Nghiên cứu 3: So sánh các phương pháp
        compare_methods(test_user_id, top_n=10)
        
        # Nghiên cứu 4: Cold-start problem
        analyze_cold_start()
        
        # Nghiên cứu 5: Decision Tree features
        analyze_decision_tree_features()
        
        print("\n" + "="*70)
        print("✅ Hoàn thành nghiên cứu!")
        print("="*70)
        
    except Exception as e:
        print(f"\n❌ Lỗi: {str(e)}")
        import traceback
        traceback.print_exc()

