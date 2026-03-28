import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==========================================
# BLOCK 1: DATA LOADING
# ==========================================
print("--- Loading Data ---")
# Using the exact filename from your VS Code explorer
DATA_FILE = 'smartphone_addiction_data.csv'
MODEL_CACHE_FILE = 'model_cache.pkl'
MODEL_TYPE = 'decision_tree_v1'
df = pd.read_csv(DATA_FILE)

# Drop unique IDs that don't help the AI learn
cols_to_drop = ['user_id', 'transaction_id', 'addiction_level']
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

# ==========================================
# BLOCK 2: PREPROCESSING
# ==========================================
print("--- Preprocessing ---")

# 1. Handle Missing Values
df.fillna(df.median(numeric_only=True), inplace=True)

# 2. Target and graph-friendly numeric summaries
target_col = 'addicted_label'

graph_features = [
    'daily_screen_time_hours',
    'social_media_hours',
    'gaming_hours',
    'sleep_hours',
    'weekend_screen_time',
    'notifications_per_day',
    'app_opens_per_day'
]
graph_labels = [
    'Daily Screen',
    'Social Media',
    'Gaming',
    'Sleep',
    'Weekend Screen',
    'Notifications',
    'App Opens'
]
dataset_means = {
    col: float(df[col].mean())
    for col in graph_features
    if col in df.columns
}

# ==========================================
# BLOCK 3: FAST MODE (CACHE) + TRAINING
# ==========================================
print("--- Preparing Model ---")

cache_file = Path(MODEL_CACHE_FILE)
csv_mtime = Path(DATA_FILE).stat().st_mtime

model = None
scaler = None
encoders = {}
feature_names = []

if cache_file.exists():
    try:
        with open(cache_file, 'rb') as f:
            cache_data = pickle.load(f)

        if cache_data.get('csv_mtime') == csv_mtime and cache_data.get('model_type') == MODEL_TYPE:
            model = cache_data['model']
            scaler = cache_data['scaler']
            encoders = cache_data['encoders']
            feature_names = cache_data['feature_names']
            print("Fast mode: loaded trained model from cache.")
            if 'accuracy' in cache_data:
                print(f"Cached Accuracy: {cache_data['accuracy'] * 100:.2f}%")
        else:
            print("Cache is stale (dataset/model changed). Re-training model...")
    except Exception:
        print("Cache file is invalid. Re-training model...")

if model is None:
    print("Training model (first run or cache refresh)...")

    # Encode categorical columns with one encoder per column
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    if target_col in categorical_cols:
        categorical_cols.remove(target_col)

    for col in categorical_cols:
        encoders[col] = LabelEncoder()
        df[col] = encoders[col].fit_transform(df[col].astype(str))

    # Define Features (X) and Target (y)
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale numeric data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Train classifier
    model = DecisionTreeClassifier(random_state=42, max_depth=6)
    model.fit(X_train, y_train)
    feature_names = X.columns.tolist()

    # Evaluate once and cache summary
    y_pred = model.predict(X_test)
    model_accuracy = accuracy_score(y_test, y_pred)
    print(f"\nFinal Accuracy: {model_accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    with open(cache_file, 'wb') as f:
        pickle.dump(
            {
                'csv_mtime': csv_mtime,
                'model_type': MODEL_TYPE,
                'model': model,
                'scaler': scaler,
                'encoders': encoders,
                'feature_names': feature_names,
                'accuracy': model_accuracy,
            },
            f,
        )
    print("Model cache updated for fast mode.")


def plot_user_vs_average(user_data):
    """Plot user behavior against dataset averages."""
    user_values = [float(user_data[col]) for col in graph_features if col in user_data]
    avg_values = [dataset_means[col] for col in graph_features if col in dataset_means]
    labels = [
        graph_labels[graph_features.index(col)]
        for col in graph_features
        if col in dataset_means and col in user_data
    ]

    if not labels:
        print("[INFO] Graph data not available.")
        return

    x = list(range(len(labels)))
    bar_width = 0.4

    plt.figure(figsize=(12, 6))
    plt.bar([i - bar_width / 2 for i in x], user_values, width=bar_width, label='User')
    plt.bar([i + bar_width / 2 for i in x], avg_values, width=bar_width, label='Dataset Avg')
    plt.xticks(x, labels, rotation=20, ha='right')
    plt.title('User vs Dataset Average Usage')
    plt.ylabel('Value')
    plt.legend()
    plt.tight_layout()
    plt.show()

# ==========================================
# BLOCK 5: USER INPUT & PREDICTION
# ==========================================
def predict_addiction():
    """Get user input and predict smartphone addiction"""
    print("\n" + "="*50)
    print("SMARTPHONE ADDICTION DETECTION SYSTEM")
    print("="*50)
    print("\n[INFO] Please enter your data to check addiction level:\n")
    
    # Show what each field means
    print("Field Descriptions:")
    print("-" * 50)
    print("1. Age: Your age in years (e.g., 25)")
    print("2. Gender: Male, Female, or Other")
    print("3. Daily screen time: Total hours per day on all devices (e.g., 8.5)")
    print("4. Social media time: Hours spent on social media daily (e.g., 4)")
    print("5. Gaming time: Hours spent gaming daily (e.g., 2)")
    print("6. Work/Study time: Hours per day (e.g., 6)")
    print("7. Sleep: Hours of sleep per night (e.g., 7)")
    print("8. Notifications: Approximate number per day (e.g., 150)")
    print("9. App opens: Approximate times you open apps per day (e.g., 80)")
    print("10. Weekend screen time: Hours on weekends (e.g., 10)")
    print("11. Stress level: Low, Medium, or High")
    print("12. Academic/Work impact: Yes or No")
    print("-" * 50 + "\n")
    
    try:
        user_data = {}
        
        # Get input for each feature with better prompts
        user_data['age'] = float(input("[1] Age (e.g., 25): "))
        gender_input = input("[2] Gender (Male/Female/Other): ").strip()
        user_data['gender'] = gender_input[0].upper() + gender_input[1:].lower() if gender_input else ""
        user_data['daily_screen_time_hours'] = float(input("[3] Daily screen time in hours (e.g., 8.5): "))
        user_data['social_media_hours'] = float(input("[4] Social media time in hours (e.g., 4): "))
        user_data['gaming_hours'] = float(input("[5] Gaming time in hours (e.g., 2): "))
        user_data['work_study_hours'] = float(input("[6] Work/Study time in hours (e.g., 6): "))
        user_data['sleep_hours'] = float(input("[7] Sleep per night in hours (e.g., 7): "))
        user_data['notifications_per_day'] = float(input("[8] Notifications per day (e.g., 150): "))
        user_data['app_opens_per_day'] = float(input("[9] App opens per day (e.g., 80): "))
        user_data['weekend_screen_time'] = float(input("[10] Weekend screen time in hours (e.g., 10): "))
        stress_input = input("[11] Stress level (Low/Medium/High): ").strip()
        user_data['stress_level'] = stress_input[0].upper() + stress_input[1:].lower() if stress_input else ""
        impact_input = input("[12] Academic/Work impact (Yes/No): ").strip()
        user_data['academic_work_impact'] = impact_input[0].upper() + impact_input[1:].lower() if impact_input else ""
        
        # Create dataframe
        user_df = pd.DataFrame([user_data])
        
        # Encode categorical columns using the same encoders from training
        for col in encoders.keys():
            if col in user_df.columns:
                # Use transform (not fit_transform) to use pre-learned mappings
                user_df[col] = encoders[col].transform(user_df[col].astype(str))
        
        # Make sure columns are in the right order
        user_df = user_df[feature_names]
        
        # Scale the data
        user_scaled = scaler.transform(user_df)
        
        # Make prediction
        prediction = model.predict(user_scaled)[0]
        probability = model.predict_proba(user_scaled)[0]
        
        # Display results
        print("\n" + "="*50)
        print("RESULTS")
        print("="*50)
        if prediction == 0:
            print("[PASS] Status: NOT ADDICTED")
            print(f"   Confidence: {probability[0]*100:.2f}%")
            print("\nRecommendations:")
            print("   - Keep maintaining healthy phone habits")
            print("   - Your usage patterns are healthy")
            print("   - Continue monitoring your screen time")
        else:
            print("[ALERT] Status: ADDICTED TO SMARTPHONE")
            print(f"   Confidence: {probability[1]*100:.2f}%")
            print("\nRecommendations to improve:")
            print("   - Reduce daily screen time gradually")
            print("   - Set specific app usage limits")
            print("   - Take regular breaks (20-20-20 rule)")
            print("   - Avoid phone use before bedtime")
            print("   - Use app blocking features")
            print("   - Consider professional help if needed")
        print("="*50 + "\n")

        show_graph = input("Show graph (user vs dataset average)? (yes/no): ").strip().lower()
        if show_graph in ['yes', 'y']:
            try:
                plot_user_vs_average(user_data)
            except Exception as e:
                print(f"[ERROR] Could not display graph: {str(e)}")
        
    except ValueError as e:
        print("\n[ERROR] Invalid input! Please check your entries:")
        print("   - Age: Enter a number (e.g., 25)")
        print("   - Gender: Enter 'Male', 'Female', or 'Other'")
        print("   - Screen/Sleep/Notifications/App opens: Enter numbers")
        print("   - Stress level: Enter 'Low', 'Medium', or 'High'")
        print("   - Academic/Work impact: Enter 'Yes' or 'No'")
        print(f"   Error detail: {str(e)}\n")
    except Exception as e:
        print(f"\n[ERROR] Error: {str(e)}")
        print("   Please check that you entered valid data and try again.\n")

# Ask if user wants to make a prediction
while True:
    choice = input("\nWould you like to check smartphone addiction? (yes/no): ").lower()
    if choice == 'yes' or choice == 'y':
        predict_addiction()
    elif choice == 'no' or choice == 'n':
        print("Thank you for using the Smartphone Addiction Detection System!")
        break
    else:
        print("Please enter 'yes' or 'no'")