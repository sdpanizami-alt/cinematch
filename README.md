# 🎬 CineMatch – Machine Learning Movie Recommendation System

**Discover movies you'll love with Machine Learning.**

CineMatch is an interactive movie recommendation platform built using Python, Scikit-learn, and Streamlit. It uses machine learning techniques to help users discover movies based on movie characteristics, user-rating patterns, and popularity.

The application combines multiple recommendation approaches to provide an interactive movie discovery experience, along with a data analytics dashboard.

---

## 🌟 Features

### 1. Movie Discovery
- Search and select movies from the MovieLens catalogue.
- Discover similar movies using machine learning.
- Filter recommendations by genre.
- Choose between different recommendation algorithms.

### 2. Multiple Recommendation Algorithms

CineMatch implements four recommendation approaches:

| Algorithm | Description |
|---|---|
| Content-Based Filtering | Uses TF-IDF and cosine similarity to identify movies with similar characteristics. |
| Collaborative Filtering | Uses Item-Based KNN and user-rating patterns to find similar movies. |
| Hybrid Recommendation | Combines movie similarity with weighted movie ratings. |
| Popularity-Based Recommendation | Uses Bayesian weighted ratings to rank movies. |

### 3. Personalized Recommendations
- Enter a MovieLens user ID.
- Explore previously rated movies.
- Generate recommendations based on rating history.
- Discover movies the user hasn't rated.

### 4. Movie Analytics Dashboard
- Explore movie genre distribution.
- Examine movie rating distributions.
- View highly rated movies.
- Explore dataset statistics.

---

## 🧠 Machine Learning

The project uses the following techniques:

- TF-IDF (Term Frequency–Inverse Document Frequency)
- Cosine Similarity
- K-Nearest Neighbors (KNN)
- Item-Based Collaborative Filtering
- Bayesian Weighted Rating

### Model Evaluation

Four recommendation approaches were evaluated using a held-out test set of 608 user-movie interactions.

| Model | Precision@5 | Hit Rate@5 | Successful Hits |
|---|---:|---:|---:|
| Content-Based | 0.000987 | 0.004934 | 3 |
| Hybrid | 0.001316 | 0.006579 | 4 |
| Collaborative | **0.007237** | **0.036184** | **22** |
| Popularity-Based | 0.006250 | 0.031250 | 19 |

**Best-performing approach:** Item-Based Collaborative Filtering (KNN).

Note: These are preliminary evaluation results from the project's random holdout experiment. They should not be interpreted as production-level accuracy guarantees.

---

## 📊 Dataset

CineMatch uses the real **MovieLens Latest Small Dataset**, provided by GroupLens Research.

Dataset information:

| Dataset | Records |
|---|---:|
| Movies | 9,742 |
| Ratings | 100,836 |
| Tags | 3,683 |
| Links | 9,742 |
| Users | 610 |

The dataset contains movie information, genres, user ratings, timestamps, and tags.

**Dataset source:**  
https://grouplens.org/datasets/movielens/latest/

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Scikit-learn | Machine learning |
| SciPy | Sparse matrices |
| Joblib | Model serialization |
| Streamlit | Interactive web application |
| Plotly | Interactive visualizations |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data analysis |
| Git & GitHub | Version control |

---

## 📁 Project Structure

```text
CineMatch/
│
├── data/
│   ├── movies.csv
│   ├── ratings.csv
│   ├── tags.csv
│   └── links.csv
│
├── notebooks/
│   └── CineMatch_ML.ipynb
│
├── models/
│   └── cinematch_model.pkl
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd CineMatch
```

### 3. Create a virtual environment (optional but recommended)

```bash
python -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Prepare the model

Ensure that the trained model is available at:

```text
models/cinematch_model.pkl
```

If the model is not included in the repository, generate it by running the machine learning notebook.

### 6. Run the application

```bash
streamlit run app.py
```

The application will be available locally at:

```text
http://localhost:8501
```

---

## 🚀 Future Improvements

Planned improvements include:

- Movie posters and additional movie information.
- Improved personalized recommendation algorithms.
- Better recommendation evaluation and optimization.
- Advanced hybrid recommendation techniques.
- Interactive movie rating functionality.
- Movie details and trailers.
- Improved user experience and interface.
- Deployment as a publicly accessible web application.

---

## ⚠️ Important Notes

- The application is built using the MovieLens dataset for educational and demonstration purposes.
- MovieLens user IDs represent dataset users, not registered CineMatch accounts.
- Recommendation quality depends on available rating and movie information.
- The saved Joblib/Pickle model should only be loaded from trusted sources.

---

## 👨‍💻 Author

**Muzzammil Nizami**

Machine Learning | Python | Data Science | Streamlit

---

## 📄 License

This project is intended for educational and portfolio demonstration purposes.

Refer to the MovieLens dataset provider's terms for dataset usage and redistribution.
