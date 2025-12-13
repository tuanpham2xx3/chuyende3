"""
Interactive Research Script for Hybrid Recommendation System
Cho phép người dùng dễ dàng thử nghiệm với các tham số khác nhau
"""

import pandas as pd
import numpy as np
from app import (
    hybrid_recommend, 
    explain_hybrid_recommendations, 
    decision_tree_explanation,
    tree_model, 
    vectorizer,
    movies,
    ratings,
    cf_model
)
from surprise import accuracy

def print_separator():
    print("\n" + "="*70 + "\n")

def show_user_stats(user_id):
    """Hiển thị thống kê về user"""
    user_ratings = ratings[ratings['userId'] == user_id]
    if len(user_ratings) == 0:
        print(f"User {user_id} không tồn tại trong dataset!")
        return False
    
    print(f"\n📊 Thống kê User {user_id}:")
    print(f"   - Số lượng ratings: {len(user_ratings)}")
    print(f"   - Rating trung bình: {user_ratings['rating'].mean():.2f}")
    print(f"   - Rating cao nhất: {user_ratings['rating'].max():.2f}")
    print(f"   - Rating thấp nhất: {user_ratings['rating'].min():.2f}")
    
    # Top genres user thích
    user_movies = movies[movies['movieId'].isin(user_ratings['movieId'])]
    genres_list = []
    for genres in user_movies['genres']:
        genres_list.extend(genres.split('|'))
    from collections import Counter
    top_genres = Counter(genres_list).most_common(5)
    print(f"   - Top genres: {', '.join([f'{g}({c})' for g, c in top_genres])}")
    
    return True

def compare_alpha_values(user_id, top_n=5):
    """So sánh kết quả với các giá trị alpha khác nhau"""
    print_separator()
    print("🔬 So sánh các giá trị Alpha (α)")
    print("   α = 0.0: Chỉ Content-Based")
    print("   α = 1.0: Chỉ Collaborative Filtering")
    print("   α = 0.7: Hybrid (mặc định)")
    print_separator()
    
    alphas = [0.0, 0.3, 0.5, 0.7, 1.0]
    results = {}
    
    for alpha in alphas:
        recommendations = hybrid_recommend(user_id, top_n=top_n, alpha=alpha)
        results[alpha] = recommendations
        print(f"\n📌 Alpha = {alpha} ({'Content-Based' if alpha == 0 else 'CF' if alpha == 1 else 'Hybrid'}):")
        for i, (title, score, _) in enumerate(recommendations, 1):
            print(f"   {i}. {title[:50]:<50} Score: {score:.3f}")
    
    return results

def analyze_recommendation(user_id, top_n=5, alpha=0.7):
    """Phân tích chi tiết gợi ý cho một user"""
    print_separator()
    print(f"🎬 Phân tích gợi ý cho User {user_id}")
    print_separator()
    
    if not show_user_stats(user_id):
        return
    
    # Lấy recommendations
    rated_movies = ratings[ratings['userId'] == user_id]['movieId'].unique()
    top_movies = hybrid_recommend(user_id, top_n=top_n, alpha=alpha)
    
    print(f"\n✨ Top {top_n} gợi ý:")
    for i, (title, score, movie_id) in enumerate(top_movies, 1):
        print(f"\n{i}. {title}")
        print(f"   Hybrid Score: {score:.3f}")
        
        # Chi tiết CF và Content-Based
        cf_pred = cf_model.predict(user_id, movie_id).est
        print(f"   - Collaborative Filtering: {cf_pred:.3f} ({alpha*100:.0f}%)")
        
        # Content-based score
        from app import movie_id_to_index, content_similarity
        if movie_id in movie_id_to_index:
            movie_idx = movie_id_to_index[movie_id]
            unrated_indices = [movie_id_to_index[mid] for mid in rated_movies 
                             if mid in movie_id_to_index]
            if unrated_indices:
                content_score = np.mean(content_similarity[movie_idx][unrated_indices])
                print(f"   - Content-Based: {content_score:.3f} ({(1-alpha)*100:.0f}%)")
        
        # Genres của phim
        movie_genres = movies[movies['movieId'] == movie_id]['genres'].values
        if len(movie_genres) > 0:
            print(f"   - Genres: {movie_genres[0]}")
    
    # Explanation
    print_separator()
    print("📝 Giải thích chi tiết:")
    explain_hybrid_recommendations(user_id, top_movies, rated_movies, alpha=alpha)
    
    return top_movies

def show_decision_tree_explanation(movie_id):
    """Hiển thị Decision Tree explanation cho một phim"""
    print_separator()
    print(f"🌳 Decision Tree Explanation cho Movie ID {movie_id}")
    print_separator()
    
    movie_info = movies[movies['movieId'] == movie_id]
    if len(movie_info) == 0:
        print(f"Movie ID {movie_id} không tồn tại!")
        return
    
    print(f"Phim: {movie_info['title'].values[0]}")
    print(f"Genres: {movie_info['genres'].values[0]}")
    print_separator()
    
    decision_tree_explanation(movie_id, tree_model, vectorizer)

def evaluate_model_accuracy():
    """Đánh giá độ chính xác của model"""
    print_separator()
    print("📊 Đánh giá độ chính xác của Model")
    print_separator()
    
    from surprise import Dataset, Reader
    from surprise.model_selection import train_test_split
    
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)
    trainset, testset = train_test_split(data, test_size=0.25, random_state=42)
    
    # Test với model đã train
    predictions = cf_model.test(testset)
    
    rmse = accuracy.rmse(predictions, verbose=False)
    mae = accuracy.mae(predictions, verbose=False)
    
    print(f"RMSE (Root Mean Square Error): {rmse:.4f}")
    print(f"MAE (Mean Absolute Error): {mae:.4f}")
    print("\nGiải thích:")
    print("- RMSE càng thấp càng tốt (0 là tốt nhất)")
    print("- MAE càng thấp càng tốt (0 là tốt nhất)")
    print(f"- Model dự đoán sai trung bình khoảng {mae:.2f} điểm trên thang 0.5-5.0")

def main_menu():
    """Menu chính"""
    print("\n" + "="*70)
    print("🔬 INTERACTIVE RESEARCH TOOL - Hybrid Recommendation System")
    print("="*70)
    print("\nChọn chức năng:")
    print("1. Phân tích gợi ý cho một user")
    print("2. So sánh các giá trị Alpha")
    print("3. Xem Decision Tree explanation cho một phim")
    print("4. Đánh giá độ chính xác model")
    print("5. Thống kê user")
    print("6. Thoát")
    
    choice = input("\nNhập lựa chọn (1-6): ").strip()
    
    if choice == "1":
        try:
            user_id = int(input("Nhập User ID: "))
            top_n = int(input("Số lượng gợi ý (mặc định 5): ") or "5")
            alpha = float(input("Alpha value (0.0-1.0, mặc định 0.7): ") or "0.7")
            analyze_recommendation(user_id, top_n, alpha)
        except ValueError:
            print("❌ Giá trị không hợp lệ!")
    
    elif choice == "2":
        try:
            user_id = int(input("Nhập User ID: "))
            top_n = int(input("Số lượng gợi ý (mặc định 5): ") or "5")
            compare_alpha_values(user_id, top_n)
        except ValueError:
            print("❌ Giá trị không hợp lệ!")
    
    elif choice == "3":
        try:
            movie_id = int(input("Nhập Movie ID: "))
            show_decision_tree_explanation(movie_id)
        except ValueError:
            print("❌ Giá trị không hợp lệ!")
    
    elif choice == "4":
        evaluate_model_accuracy()
    
    elif choice == "5":
        try:
            user_id = int(input("Nhập User ID: "))
            show_user_stats(user_id)
        except ValueError:
            print("❌ Giá trị không hợp lệ!")
    
    elif choice == "6":
        print("\n👋 Tạm biệt!")
        return False
    
    else:
        print("❌ Lựa chọn không hợp lệ!")
    
    return True

if __name__ == "__main__":
    print("\n🚀 Đang tải dữ liệu và model...")
    print("   (Lần đầu chạy có thể mất vài phút để train model)")
    
    running = True
    while running:
        running = main_menu()
        if running:
            input("\nNhấn Enter để tiếp tục...")

