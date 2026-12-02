import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Wholesale Customer Segmentation",
    page_icon="🛒",
    layout="wide",
)

st.title("Wholesale Customer Segmentation")
st.caption("Unsupervised learning • Customer spending patterns")


# =========================================================
# DATASET
# =========================================================
DATA_FILE = "Wholesale customers data.csv"
LOCAL_DATA_PATH = Path(DATA_FILE)

# Fallback to the path supplied by the user
WINDOWS_DATA_PATH = Path(
    r"C:\Users\admin\Desktop\Tops Technology\Machine Learning\data set"
    r"\0 Projects\0 Final Projects\Project 5 - Clustering"
    r"\Wholesale customers data.csv"
)

SPENDING_COLUMNS = [
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen",
]
DETAIL_COLUMNS = ["Channel", "Region"]


@st.cache_data
def load_csv(path_string):
    return pd.read_csv(path_string)


def load_dataset():
    if LOCAL_DATA_PATH.exists():
        return load_csv(str(LOCAL_DATA_PATH))
    if WINDOWS_DATA_PATH.exists():
        return load_csv(str(WINDOWS_DATA_PATH))
    return None


raw_df = load_dataset()

if raw_df is None:
    st.error("Dataset file was not found.")
    st.info(
        "Place 'Wholesale customers data.csv' in the same folder as this "
        "Python file, or update WINDOWS_DATA_PATH in the code."
    )
    st.code(str(WINDOWS_DATA_PATH))
    st.stop()

raw_df.columns = raw_df.columns.astype(str).str.strip()

required_columns = DETAIL_COLUMNS + SPENDING_COLUMNS
missing_columns = [column for column in required_columns if column not in raw_df.columns]

if missing_columns:
    st.error(f"Required columns are missing: {missing_columns}")
    st.stop()

# Keep the original data for summary and show cleaned data separately
df = raw_df.copy()
for column in SPENDING_COLUMNS:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna(subset=SPENDING_COLUMNS).copy()
df = df[(df[SPENDING_COLUMNS] >= 0).all(axis=1)].copy()
df = df.reset_index(drop=True)

if df.empty:
    st.error("No valid rows remain after cleaning.")
    st.stop()

# Clustering uses only the six spending fields. Channel/Region are descriptive.
scaler = StandardScaler()
scaled_array = scaler.fit_transform(df[SPENDING_COLUMNS])
scaled_df = pd.DataFrame(scaled_array, columns=SPENDING_COLUMNS)


# =========================================================
# HELPERS
# =========================================================
def make_pca_chart(features, labels, title):
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(features)
    plot_df = pd.DataFrame({
        "PCA Component 1": coords[:, 0],
        "PCA Component 2": coords[:, 1],
        "Cluster": pd.Series(labels).astype(str),
    })
    fig = px.scatter(
        plot_df,
        x="PCA Component 1",
        y="PCA Component 2",
        color="Cluster",
        title=title,
        hover_data=["Cluster"],
    )
    fig.update_layout(legend_title_text="Cluster")
    return fig


def safe_silhouette(features, labels, exclude_noise=False):
    labels = np.asarray(labels)
    if exclude_noise:
        mask = labels != -1
        features = np.asarray(features)[mask]
        labels = labels[mask]

    if len(features) < 3 or len(np.unique(labels)) < 2:
        return None
    if len(np.unique(labels)) >= len(features):
        return None

    try:
        return float(silhouette_score(features, labels))
    except Exception:
        return None


def add_cluster_labels(base_df, labels):
    result = base_df.copy()
    result["Cluster"] = np.asarray(labels)
    return result


def cluster_profile(data, labels):
    temp = data[SPENDING_COLUMNS].copy()
    temp["Cluster"] = np.asarray(labels)
    profile = temp.groupby("Cluster")[SPENDING_COLUMNS].mean()
    profile.insert(0, "Customer Count", temp.groupby("Cluster").size())
    return profile.reset_index()


def download_csv_button(data, filename, label):
    st.download_button(
        label=label,
        data=data.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Section",
    [
        "Home",
        "Data Summary",
        "EDA",
        "Data Preprocessing",
        "Train Clustering Model",
        "Cluster Analysis",
        "Customer Segmentation",
    ],
)

st.sidebar.divider()
st.sidebar.caption("Dataset: Wholesale Customers")


# =========================================================
# HOME
# =========================================================
if page == "Home":
    st.subheader("Project Overview")
    st.write(
        "This app discovers customer groups from annual spending across "
        "six wholesale product categories. Since the dataset has no target "
        "label, this is an unsupervised clustering project."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers", f"{len(df):,}")
    col2.metric("Original Columns", raw_df.shape[1])
    col3.metric("Clustering Features", len(SPENDING_COLUMNS))
    col4.metric("Missing Values After Cleaning", int(df.isna().sum().sum()))

    st.subheader("Dataset Preview")
    st.dataframe(raw_df.head(10), use_container_width=True)

    st.subheader("Project Workflow")
    st.write(
        "Data Summary → EDA → Preprocessing and Scaling → Clustering "
        "Model → Cluster Analysis → Customer Segmentation"
    )

    st.info(
        "Channel and Region are retained for interpretation. They are not "
        "used as clustering features; the six spending columns are used."
    )


# =========================================================
# DATA SUMMARY
# =========================================================
elif page == "Data Summary":
    st.subheader("Data Summary")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{raw_df.shape[0]:,}")
    c2.metric("Columns", raw_df.shape[1])
    c3.metric("Duplicate Rows", int(raw_df.duplicated().sum()))
    c4.metric("Missing Cells", int(raw_df.isna().sum().sum()))

    st.subheader("Column Information")
    info_df = pd.DataFrame({
        "Column": raw_df.columns,
        "Data Type": raw_df.dtypes.astype(str).values,
        "Missing Values": raw_df.isna().sum().values,
        "Unique Values": raw_df.nunique().values,
    })
    st.dataframe(info_df, use_container_width=True)

    st.subheader("Statistical Summary")
    st.dataframe(raw_df.describe(include="all").T, use_container_width=True)

    st.subheader("Dataset Preview")
    st.dataframe(raw_df, use_container_width=True)


# =========================================================
# EDA
# =========================================================
elif page == "EDA":
    st.subheader("Exploratory Data Analysis")

    tab1, tab2, tab3 = st.tabs(["Univariate Analysis", "Bivariate Analysis", "Multivariate Analysis"])

    with tab1:
        selected_feature = st.selectbox(
            "Select spending feature",
            SPENDING_COLUMNS,
            key="eda_univariate_feature",
        )
        chart_type = st.selectbox(
            "Chart type",
            ["Histogram", "Box Plot"],
            key="eda_univariate_chart",
        )

        if chart_type == "Histogram":
            fig = px.histogram(
                df,
                x=selected_feature,
                nbins=35,
                title=f"Distribution of {selected_feature}",
            )
        else:
            fig = px.box(
                df,
                y=selected_feature,
                points="outliers",
                title=f"Box Plot of {selected_feature}",
            )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(df[[selected_feature]].describe().T, use_container_width=True)

    with tab2:
        x_feature = st.selectbox("X-axis feature", SPENDING_COLUMNS, index=0, key="eda_x")
        y_feature = st.selectbox("Y-axis feature", SPENDING_COLUMNS, index=1, key="eda_y")
        color_by = st.selectbox(
            "Color points by",
            ["None"] + DETAIL_COLUMNS,
            key="eda_color",
        )

        color_arg = None if color_by == "None" else color_by
        fig = px.scatter(
            df,
            x=x_feature,
            y=y_feature,
            color=color_arg,
            title=f"{x_feature} vs {y_feature}",
            hover_data=DETAIL_COLUMNS,
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.write("Correlation between the six spending features.")
        corr = df[SPENDING_COLUMNS].corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            title="Spending Feature Correlation",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
        )
        st.plotly_chart(fig, use_container_width=True)

        avg_spending = df[SPENDING_COLUMNS].mean().sort_values(ascending=False).reset_index()
        avg_spending.columns = ["Product Category", "Average Spending"]
        fig = px.bar(
            avg_spending,
            x="Product Category",
            y="Average Spending",
            title="Average Spending by Product Category",
        )
        st.plotly_chart(fig, use_container_width=True)

        detail_choice = st.selectbox("Compare average spending by", DETAIL_COLUMNS)
        grouped = df.groupby(detail_choice)[SPENDING_COLUMNS].mean().reset_index()
        long_grouped = grouped.melt(
            id_vars=[detail_choice],
            var_name="Product Category",
            value_name="Average Spending",
        )
        fig = px.bar(
            long_grouped,
            x=detail_choice,
            y="Average Spending",
            color="Product Category",
            barmode="group",
            title=f"Average Spending by {detail_choice}",
        )
        st.plotly_chart(fig, use_container_width=True)


# =========================================================
# DATA PREPROCESSING
# =========================================================
elif page == "Data Preprocessing":
    st.subheader("Data Preprocessing")

    st.write("Cleaning steps applied to the dataset:")
    st.write("1. Converted the six spending columns to numeric values.")
    st.write("2. Removed rows with missing spending values.")
    st.write("3. Removed rows containing negative spending values.")
    st.write("4. Standardized spending features using StandardScaler.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows Before Cleaning", len(raw_df))
    c2.metric("Rows After Cleaning", len(df))
    c3.metric("Rows Removed", len(raw_df) - len(df))

    st.subheader("Cleaned Dataset")
    st.dataframe(df, use_container_width=True)
    download_csv_button(df, "wholesale_customers_cleaned.csv", "Download Cleaned Data")

    st.subheader("Scaled Spending Features")
    st.write("StandardScaler transforms each spending feature to a comparable scale.")
    st.dataframe(scaled_df.head(10), use_container_width=True)
    download_csv_button(scaled_df, "wholesale_customers_scaled.csv", "Download Scaled Data")


# =========================================================
# TRAIN CLUSTERING MODEL
# =========================================================
elif page == "Train Clustering Model":
    st.subheader("Train Clustering Model")

    algorithm = st.selectbox(
        "Select Clustering Algorithm",
        ["K-Means", "Hierarchical Clustering", "DBSCAN"],
        key="train_algorithm",
    )

    labels = None
    model = None

    if algorithm == "K-Means":
        k = st.slider("Number of clusters (K)", 2, 10, 3)
        random_state = st.number_input("Random state", 0, 1000, 42)
        if st.button("Train K-Means", type="primary"):
            model = KMeans(n_clusters=k, random_state=int(random_state), n_init=10)
            labels = model.fit_predict(scaled_array)

    elif algorithm == "Hierarchical Clustering":
        k = st.slider("Number of clusters", 2, 10, 3)
        linkage_method = st.selectbox("Linkage method", ["ward", "complete", "average", "single"])
        if st.button("Train Hierarchical Clustering", type="primary"):
            model = AgglomerativeClustering(n_clusters=k, linkage=linkage_method)
            labels = model.fit_predict(scaled_array)

    else:
        eps = st.slider("Epsilon (eps)", 0.1, 5.0, 1.5, 0.1)
        min_samples = st.slider("Minimum samples", 2, 20, 5)
        if st.button("Train DBSCAN", type="primary"):
            model = DBSCAN(eps=eps, min_samples=min_samples)
            labels = model.fit_predict(scaled_array)

    if labels is not None:
        result_df = add_cluster_labels(df, labels)
        score = safe_silhouette(
            scaled_array,
            labels,
            exclude_noise=(algorithm == "DBSCAN"),
        )
        cluster_count = len(set(labels)) - (1 if -1 in labels else 0)
        noise_count = int(np.sum(np.asarray(labels) == -1))

        c1, c2, c3 = st.columns(3)
        c1.metric("Clusters Found", cluster_count)
        c2.metric("Noise Customers", noise_count if algorithm == "DBSCAN" else "N/A")
        c3.metric("Silhouette Score", f"{score:.4f}" if score is not None else "N/A")

        st.subheader("Cluster Visualization")
        st.plotly_chart(
            make_pca_chart(scaled_array, labels, f"{algorithm} — PCA Visualization"),
            use_container_width=True,
        )

        st.subheader("Clustered Customer Data")
        st.dataframe(result_df, use_container_width=True)
        download_csv_button(
            result_df,
            f"{algorithm.lower().replace(' ', '_')}_cluster_results.csv",
            "Download Cluster Results",
        )

        if algorithm == "K-Means":
            st.subheader("K-Means Cluster Centers (Original Spending Scale)")
            centers = scaler.inverse_transform(model.cluster_centers_)
            centers_df = pd.DataFrame(centers, columns=SPENDING_COLUMNS)
            centers_df.insert(0, "Cluster", range(len(centers_df)))
            st.dataframe(centers_df, use_container_width=True)


# =========================================================
# CLUSTER ANALYSIS
# =========================================================
elif page == "Cluster Analysis":
    st.subheader("Cluster Analysis")

    algorithm = st.selectbox(
        "Choose algorithm for cluster analysis",
        ["K-Means", "Hierarchical Clustering", "DBSCAN"],
    )

    if algorithm == "K-Means":
        k = st.slider("K-Means cluster count", 2, 10, 3, key="analysis_k")
        analysis_model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = analysis_model.fit_predict(scaled_array)

    elif algorithm == "Hierarchical Clustering":
        k = st.slider("Hierarchical cluster count", 2, 10, 3, key="analysis_hk")
        analysis_model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels = analysis_model.fit_predict(scaled_array)

    else:
        eps = st.slider("DBSCAN eps", 0.1, 5.0, 1.5, 0.1, key="analysis_eps")
        min_samples = st.slider("DBSCAN minimum samples", 2, 20, 5, key="analysis_min")
        analysis_model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = analysis_model.fit_predict(scaled_array)

    profile = cluster_profile(df, labels)

    st.subheader("Cluster Profile — Average Spending")
    st.dataframe(profile, use_container_width=True)

    chart_df = profile.melt(
        id_vars=["Cluster"],
        value_vars=SPENDING_COLUMNS,
        var_name="Product Category",
        value_name="Average Spending",
    )
    fig = px.bar(
        chart_df,
        x="Cluster",
        y="Average Spending",
        color="Product Category",
        barmode="group",
        title="Average Spending by Cluster",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Customer Count per Cluster")
    counts = pd.Series(labels).value_counts().sort_index().rename_axis("Cluster").reset_index(name="Customers")
    fig = px.bar(counts, x="Cluster", y="Customers", title="Cluster Sizes")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster Distribution by Channel and Region")
    detail_df = df[DETAIL_COLUMNS].copy()
    detail_df["Cluster"] = labels
    detail_choice = st.selectbox("Select customer detail", DETAIL_COLUMNS)
    detail_counts = detail_df.groupby(["Cluster", detail_choice]).size().reset_index(name="Customers")
    fig = px.bar(
        detail_counts,
        x="Cluster",
        y="Customers",
        color=detail_choice,
        barmode="group",
        title=f"Cluster Distribution by {detail_choice}",
    )
    st.plotly_chart(fig, use_container_width=True)

    download_csv_button(profile, "wholesale_cluster_profile.csv", "Download Cluster Profile")


# =========================================================
# CUSTOMER SEGMENTATION
# =========================================================
elif page == "Customer Segmentation":
    st.subheader("Customer Segmentation")
    st.write(
        "Enter a customer's annual spending values. The app will assign "
        "the customer to the nearest K-Means cluster and show that segment's profile."
    )

    k = st.slider("Number of K-Means clusters", 2, 10, 3, key="segment_k")
    input_values = {}

    col1, col2 = st.columns(2)
    for index, feature in enumerate(SPENDING_COLUMNS):
        with col1 if index % 2 == 0 else col2:
            input_values[feature] = st.number_input(
                feature.replace("_", " "),
                min_value=0.0,
                value=float(df[feature].median()),
                step=100.0,
                key=f"customer_{feature}",
            )

    if st.button("Predict Customer Segment", type="primary"):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(scaled_array)

        customer_df = pd.DataFrame([input_values], columns=SPENDING_COLUMNS)
        customer_scaled = scaler.transform(customer_df)
        cluster_label = int(model.predict(customer_scaled)[0])

        st.success(f"Customer assigned to Cluster {cluster_label}")

        profile = cluster_profile(df, model.labels_)
        segment_profile = profile[profile["Cluster"] == cluster_label]

        st.subheader("Customer Spending Input")
        st.dataframe(customer_df, use_container_width=True)

        st.subheader("Assigned Segment Profile")
        st.dataframe(segment_profile, use_container_width=True)

        st.caption(
            "Cluster labels are identifiers, not rankings. Compare the segment's "
            "average spending values to understand its customer pattern."
        )
