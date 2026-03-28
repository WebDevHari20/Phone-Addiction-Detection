📱 Smartphone Addiction Detection System
Hey there! This is a minor project I built for my AIML course. It’s a Python-based tool that tries to predict whether someone is addicted to their smartphone based on their daily habits (like how much they sleep versus how many times they check their notifications).

I used a Decision Tree Classifier because I wanted to see the actual "logic" the AI uses to make a decision, which makes it way easier to explain during a viva!

✨ What this project does
Interactive Testing: You don't just run a script; it actually asks you questions about your habits and tells you your addiction risk on the spot.

Smart Comparison: After the prediction, it shows a graph comparing your stats (Screen Time, Gaming, etc.) against the average user in the dataset.

Fast Loading: I implemented a caching system using pickle. If the dataset hasn't changed, the model loads instantly without retraining.

Confidence Scores: It doesn't just say "Yes" or "No"—it tells you how confident the AI is (e.g., "90% sure you're addicted").

🧠 How it works (The Tech Stuff)
The Data: I used a dataset from Kaggle focused on digital habits.

Preprocessing: Cleaned up missing values and used LabelEncoder for things like Gender and Stress Levels.

Scaling: Used StandardScaler so that high numbers (like 200 notifications) don't confuse the model when compared to small numbers (like 5 hours of sleep).

The Model: A Decision Tree with a max_depth of 6. This keeps the tree simple enough to be accurate without "overfitting."

🛠️ Built With
Python 3.14 (The latest and greatest!)

Scikit-Learn (For the machine learning logic)

Pandas & NumPy (For data handling)

Matplotlib & Seaborn (For the cool comparison charts)


🚀 Getting Started
If you want to try it out yourself:


1. Clone the repo:

Bash
> git clone https://github.com/WebDevHari20/Phone-Addiction-Detection.git

2. Install the dependencies:

Bash
> pip install pandas scikit-learn matplotlib seaborn


3. Fire it up:

Bash
> python index.py


--------------ALERT---------------
dont push any thing in the main branch 
