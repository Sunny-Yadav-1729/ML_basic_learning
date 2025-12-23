import streamlit as st
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings

from sklearn.datasets import make_blobs, make_regression, load_iris
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR
from sklearn.ensemble import VotingClassifier, VotingRegressor

warnings.filterwarnings("ignore")

# -------------------- DATASET FUNCTIONS -------------------- #
def give_dataset_classification():
    lists = []
    for i in range(5):
        x, y = make_blobs(100, centers=2, n_features=2, cluster_std=1.7, random_state=42 * i)
        lists.append((f"Dataset_{i+1}", x, y))
    iris = sns.load_dataset('iris')
    x, y = np.array(iris.iloc[:, :4]), iris.iloc[:, -1]
    lists.append(('iris', x, y))
    return lists

def give_dataset_regression():
    lists = []
    for i in range(5):
        x, y = make_regression(100, n_features=1, noise=12, random_state=42 * i)
        lists.append((f"Dataset_{i+1}", x, y))
    return lists

# -------------------- PLOTTING FUNCTIONS -------------------- #
def plot_decision_region(ax, model, X, y, title):
    # Only for 2D classification
    if X.shape[1] < 2:
        raise ValueError("Decision region requires 2D features")
    
    a = np.arange(X[:, 0].min() - 1, X[:, 0].max() + 1, 0.05)
    b = np.arange(X[:, 1].min() - 1, X[:, 1].max() + 1, 0.05)
    XX, YY = np.meshgrid(a, b)
    input_array = np.c_[XX.ravel(), YY.ravel()]

    model.fit(X, y)
    Z = model.predict(input_array)
    Z = Z.reshape(XX.shape)

    ax.contourf(XX, YY, Z, alpha=0.3, cmap='rainbow')
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap='rainbow', edgecolors='k', s=25)
    ax.set_title(title)

def load_initial_graph(dataset, dtype, classifier, regression, ax):
    if dtype == 'Regression':
        idx = int(dataset[-1]) - 1
        n, x, y = regression[idx]
        ax.scatter(x=x, y=y, cmap='rainbow')
        return x, y
    else:
        if dataset == 'iris':
            n, x, y = classifier[-1]
            y = LabelEncoder().fit_transform(y)
            x = x[:, :2]  # only 2 features for visualization
        else:
            idx = int(dataset[-1]) - 1
            n, x, y = classifier[idx]
        ax.scatter(x=x.T[0], y=x.T[1], c=y, cmap='rainbow')
        return x, y

# -------------------- MAIN APP -------------------- #
classification_dataset = give_dataset_classification()
regression_dataset = give_dataset_regression()

st.sidebar.header("🧠 Voting Ensemble")
problem_types = ['Regression', 'Classification']
typeOf = st.sidebar.selectbox('Choose Problem Type', options=problem_types)

name_classification = [i[0] for i in classification_dataset]
name_regression = [i[0] for i in regression_dataset]
dataset = st.sidebar.selectbox('Choose dataset', options=name_regression if typeOf == 'Regression' else name_classification)

# Algorithms
regression_algos = [LinearRegression(), DecisionTreeRegressor(), SVR()]
classification_algos = [
    LogisticRegression(),
    DecisionTreeClassifier(),
    KNeighborsClassifier(),
    SVC(probability=True)  # needed for soft voting
]

algorithms = st.sidebar.multiselect(
    label='Choose Algorithms',
    options=regression_algos if typeOf == 'Regression' else classification_algos
)

# Voting type for classification
voting_type = 'hard'
if typeOf == 'Classification':
    voting_type = st.sidebar.selectbox('Choose Voting Type', ['hard', 'soft'])

# Draw initial dataset
fig, ax = plt.subplots()
X, y = load_initial_graph(dataset, typeOf, classification_dataset, regression_dataset, ax)
st.pyplot(fig)

# -------------------- RUN MODEL -------------------- #
if st.sidebar.button('Run Algorithm'):
    if not algorithms:
        st.sidebar.warning("⚠️ Please select at least one algorithm.")
    else:
        st.sidebar.subheader("📊 Individual Model Scores")
        for model in algorithms:
            score = cross_val_score(model, X, y, cv=5, scoring='r2' if typeOf == 'Regression' else 'accuracy')
            st.sidebar.write(f"{model.__class__.__name__}: {np.round(score.mean(), 3)}")

        # Initialize ensemble
        fig, axs = plt.subplots(1, len(algorithms) + 2, figsize=(5 * (len(algorithms) + 1), 4))
        if len(algorithms) == 1:
            axs = [axs]

        # Plot decision regions
        for i, model in enumerate(algorithms):
            plot_decision_region(axs[i], model, X, y, title=model.__class__.__name__)

        # Voting Ensemble
        try:
            if typeOf == 'Classification':
                vc = VotingClassifier([(m.__class__.__name__, m) for m in algorithms], voting=voting_type)
                score = cross_val_score(vc, X, y, cv=5, scoring='accuracy')
                st.sidebar.subheader(f"🧩 Voting ({voting_type}) Accuracy: {np.round(score.mean(), 3)}")
                plot_decision_region(axs[-1], vc, X, y, f"Voting ({voting_type})")
            else:
                vr = VotingRegressor([(m.__class__.__name__, m) for m in algorithms])
                score = cross_val_score(vr, X, y, cv=5, scoring='r2')
                st.sidebar.subheader(f"🧩 Voting R²: {np.round(score.mean(), 3)}")
                if X.shape[1] == 1:  # 1D regression
                    vr.fit(X, y)
                    x_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
                    y_pred = vr.predict(x_line)
                    axs[-1].scatter(X, y, color='blue', label='Data')
                    axs[-1].plot(x_line, y_pred, color='red', label='Voting Prediction')
                    axs[-1].set_title("Voting Regressor")
                else:  # 2D regression
                    # use existing meshgrid plot if you want
                    plot_decision_region(axs[i], model, X, y, title=model.__class__.__name__)
                    pass

        except Exception as e:
            st.sidebar.error(f"❌ Voting failed: {e}")

        st.pyplot(fig)
