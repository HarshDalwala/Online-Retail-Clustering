import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.figure_factory as ff
import matplotlib.pyplot as plt
import pickle
from pathlib import Path
from io import BytesIO

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering

from scipy.cluster.hierarchy import linkage, dendrogram


# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Online Retail Customer Segmentation",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Online Retail - Customer Segmentation")
st.caption("Unsupervised Machine Learning Project")


# ---------------------------------------------------------
# Data Collection
# Keep OnlineRetail.csv in the same folder as this Python file,
# OR update the full path below.
# ---------------------------------------------------------
base_folder = Path(
    r"C:\Users\admin\Desktop\Tops Technology\Machine Learning\data set\0 Projects\0 Final Projects\Project 5 - Clustering - online retail\OnlineRetail.csv"
)

if not base_folder.exists():
    local_folder = Path(__file__).resolve().parent
    possible_files = [
        local_folder / "OnlineRetail.csv",
        local_folder / "OnlineRetail(1).csv"
    ]

    dataset_path = next(
        (file for file in possible_files if file.exists()),
        None
    )
else:
    dataset_path = base_folder

if dataset_path is None:
    st.error(
        "Dataset file not found. Please check the CSV path or keep "
        "'OnlineRetail.csv' in the same folder as this Python file."
    )
    st.stop()


@st.cache_data
def load_data(file_path):
    return pd.read_csv(file_path, encoding="latin1")


df_original = load_data(str(dataset_path))


# ---------------------------------------------------------
# Data Cleaning
# Same main cleaning approach as the Jupyter Notebook:
# inspect missing values, remove duplicates, and drop missing rows.
# ---------------------------------------------------------
@st.cache_data
def clean_data(data):
    cleaned = data.copy()

    cleaned.columns = cleaned.columns.str.strip()

    # Remove duplicate records
    duplicates = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates()

    # Remove rows with missing values
    missing_rows = int(cleaned.isnull().any(axis=1).sum())
    cleaned = cleaned.dropna().copy()

    # Convert dates to datetime
    cleaned["InvoiceDate"] = pd.to_datetime(
        cleaned["InvoiceDate"],
        dayfirst=True,
        errors="coerce"
    )

    # Remove rows with invalid dates
    invalid_dates = int(cleaned["InvoiceDate"].isnull().sum())
    cleaned = cleaned.dropna(subset=["InvoiceDate"]).copy()

    # Set numeric values to numeric data types
    cleaned["Quantity"] = pd.to_numeric(
        cleaned["Quantity"], errors="coerce"
    )
    cleaned["UnitPrice"] = pd.to_numeric(
        cleaned["UnitPrice"], errors="coerce"
    )
    cleaned["CustomerID"] = pd.to_numeric(
        cleaned["CustomerID"], errors="coerce"
    )

    cleaned = cleaned.dropna(
        subset=["Quantity", "UnitPrice", "CustomerID"]
    ).copy()

    return cleaned, duplicates, missing_rows, invalid_dates


df, duplicate_count, missing_row_count, invalid_date_count = clean_data(
    df_original
)

if df.empty:
    st.error("No usable records remain after data cleaning.")
    st.stop()


# ---------------------------------------------------------
# Customer Feature Engineering
# Create customer-level dataset from transaction data.
# ---------------------------------------------------------
@st.cache_data
def create_customer_features(data):
    retail = data.copy()

    # Calculate transaction-level sales
    retail["Sales"] = retail["Quantity"] * retail["UnitPrice"]

    # Customer-wise total sales
    customer_sale = retail.groupby("CustomerID")["Sales"].sum()

    # Customer-wise number of unique orders
    customer_orders = retail.groupby("CustomerID")["InvoiceNo"].nunique()

    # First and last order date for each customer
    order_dates = retail.groupby("CustomerID")["InvoiceDate"].agg(
        ["min", "max"]
    )

    # Difference between first and last order date
    reorder_time = (
        order_dates["max"] - order_dates["min"]
    ).dt.days

    # Final customer-level dataset
    customer_data = pd.DataFrame({
        "CustomerSale": customer_sale,
        "NumberOfOrders": customer_orders,
        "ReorderTime": reorder_time
    })

    customer_data.reset_index(inplace=True)
    customer_data.dropna(
        subset=["CustomerSale", "NumberOfOrders", "ReorderTime"],
        inplace=True
    )

    return customer_data


customer_df = create_customer_features(df)

if customer_df.empty:
    st.error("Customer-level dataset could not be created.")
    st.stop()


# ---------------------------------------------------------
# Feature Selection and Scaling
# CustomerID is an identifier, so it is not used for clustering.
# ---------------------------------------------------------
feature_columns = [
    "CustomerSale",
    "NumberOfOrders",
    "ReorderTime"
]

X = customer_df[feature_columns].copy()

scaler = StandardScaler()
X_scaled_array = scaler.fit_transform(X)

X_scaled = pd.DataFrame(
    X_scaled_array,
    columns=feature_columns,
    index=X.index
)


# ---------------------------------------------------------
# Sidebar: Navigation ONLY
# ---------------------------------------------------------
st.sidebar.header("Navigation")

if "active_section" not in st.session_state:
    st.session_state.active_section = "Data Collection"

if st.sidebar.button("Data Collection", use_container_width=True):
    st.session_state.active_section = "Data Collection"

if st.sidebar.button("Data Cleaning", use_container_width=True):
    st.session_state.active_section = "Data Cleaning"

if st.sidebar.button("Customer Feature Engineering", use_container_width=True):
    st.session_state.active_section = "Customer Feature Engineering"

if st.sidebar.button("EDA - Exploratory Data Analysis", use_container_width=True):
    st.session_state.active_section = "EDA"

if st.sidebar.button("Feature Scaling", use_container_width=True):
    st.session_state.active_section = "Feature Scaling"

if st.sidebar.button("Elbow Method", use_container_width=True):
    st.session_state.active_section = "Elbow Method"

if st.sidebar.button("K-Means Clustering", use_container_width=True):
    st.session_state.active_section = "K-Means Clustering"

if st.sidebar.button("DBSCAN Clustering", use_container_width=True):
    st.session_state.active_section = "DBSCAN Clustering"

if st.sidebar.button("Hierarchical Clustering", use_container_width=True):
    st.session_state.active_section = "Hierarchical Clustering"

if st.sidebar.button("Dendrogram", use_container_width=True):
    st.session_state.active_section = "Dendrogram"

if st.sidebar.button("Cluster Analysis", use_container_width=True):
    st.session_state.active_section = "Cluster Analysis"

if st.sidebar.button("New Customer Segment", use_container_width=True):
    st.session_state.active_section = "New Customer Segment"

if st.sidebar.button("Download Results", use_container_width=True):
    st.session_state.active_section = "Download Results"

active_section = st.session_state.active_section


# ---------------------------------------------------------
# Main Screen: Section-specific Settings
# ---------------------------------------------------------
kmeans_clusters = st.session_state.get("kmeans_clusters", 3)
dbscan_eps = st.session_state.get("dbscan_eps", 0.5)
dbscan_min_samples = st.session_state.get("dbscan_min_samples", 5)
hierarchical_clusters = st.session_state.get("hierarchical_clusters", 3)

if active_section == "K-Means Clustering":
    st.header("K-Means Clustering Settings")

    kmeans_clusters = st.slider(
        "Select Number of Clusters",
        min_value=2,
        max_value=10,
        value=int(kmeans_clusters),
        step=1,
        key="kmeans_clusters"
    )

elif active_section == "DBSCAN Clustering":
    st.header("DBSCAN Clustering Settings")

    dbscan_eps = st.number_input(
        "Select Epsilon (eps)",
        min_value=0.1,
        max_value=5.0,
        value=float(dbscan_eps),
        step=0.1,
        key="dbscan_eps"
    )

    dbscan_min_samples = st.number_input(
        "Select Minimum Samples",
        min_value=2,
        max_value=50,
        value=int(dbscan_min_samples),
        step=1,
        key="dbscan_min_samples"
    )

elif active_section == "Hierarchical Clustering":
    st.header("Hierarchical Clustering Settings")

    hierarchical_clusters = st.slider(
        "Select Number of Clusters",
        min_value=2,
        max_value=10,
        value=int(hierarchical_clusters),
        step=1,
        key="hierarchical_clusters"
    )

# Remove results if the user changes the parameters used to create them.
if (
    "saved_kmeans_clusters" in st.session_state
    and st.session_state.saved_kmeans_clusters != int(kmeans_clusters)
):
    st.session_state.pop("kmeans_model", None)
    st.session_state.pop("kmeans_df", None)
    st.session_state.pop("saved_kmeans_clusters", None)

if (
    "saved_dbscan_settings" in st.session_state
    and st.session_state.saved_dbscan_settings != (float(dbscan_eps), int(dbscan_min_samples))
):
    st.session_state.pop("dbscan_model", None)
    st.session_state.pop("dbscan_df", None)
    st.session_state.pop("saved_dbscan_settings", None)

if (
    "saved_hierarchical_clusters" in st.session_state
    and st.session_state.saved_hierarchical_clusters != int(hierarchical_clusters)
):
    st.session_state.pop("hierarchical_model", None)
    st.session_state.pop("hierarchical_df", None)
    st.session_state.pop("saved_hierarchical_clusters", None)


# ---------------------------------------------------------
# Helper: Cluster Profile
# ---------------------------------------------------------
def show_cluster_profile(data, cluster_column):
    profile = (
        data.groupby(cluster_column)[feature_columns]
        .mean()
        .round(2)
    )

    counts = data[cluster_column].value_counts().sort_index()
    profile.insert(0, "CustomerCount", counts)

    st.subheader("Cluster-wise Customer Analysis")
    st.dataframe(profile, use_container_width=True)

    return profile


# ---------------------------------------------------------
# Helper: Scatter Plot
# ---------------------------------------------------------
def show_cluster_scatter(data, cluster_column, title):
    chart = px.scatter(
        data,
        x="NumberOfOrders",
        y="CustomerSale",
        color=cluster_column,
        hover_data=["CustomerID", "ReorderTime"],
        title=title
    )

    st.plotly_chart(chart, use_container_width=True)


# ---------------------------------------------------------
# Data Collection
# ---------------------------------------------------------
if active_section == "Data Collection":
    st.header("Data Collection")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Transactions", f"{df_original.shape[0]:,}")
    col2.metric("Total Columns", df_original.shape[1])
    col3.metric("Unique Customers", f"{df_original['CustomerID'].nunique():,}")

    st.subheader("Dataset Path")
    st.write(str(dataset_path))

    st.subheader("Dataset Preview")
    st.dataframe(df_original.head(), use_container_width=True)

    st.subheader("Dataset Columns")
    st.write(df_original.columns.tolist())

    st.subheader("Dataset Information")
    info_df = pd.DataFrame({
        "Column": df_original.columns,
        "Data Type": df_original.dtypes.astype(str).values,
        "Missing Values": df_original.isnull().sum().values
    })
    st.dataframe(info_df, use_container_width=True)

    st.subheader("Dataset Description")
    st.dataframe(
        df_original.describe(include="all").transpose(),
        use_container_width=True
    )


# ---------------------------------------------------------
# Data Cleaning
# ---------------------------------------------------------
elif active_section == "Data Cleaning":
    st.header("Data Cleaning")

    col1, col2, col3 = st.columns(3)
    col1.metric("Original Rows", f"{df_original.shape[0]:,}")
    col2.metric("Cleaned Rows", f"{df.shape[0]:,}")
    col3.metric("Duplicates Removed", f"{duplicate_count:,}")

    st.subheader("Missing Values Before Cleaning")
    missing_before = df_original.isnull().sum().reset_index()
    missing_before.columns = ["Column", "Missing Values"]
    st.dataframe(missing_before, use_container_width=True)

    st.subheader("Missing Values After Cleaning")
    missing_after = df.isnull().sum().reset_index()
    missing_after.columns = ["Column", "Missing Values"]
    st.dataframe(missing_after, use_container_width=True)

    st.subheader("Cleaning Steps")
    st.write("1. Checked missing values and duplicate records.")
    st.write("2. Removed duplicate transaction rows.")
    st.write("3. Removed rows containing missing values, following the notebook workflow.")
    st.write("4. Converted InvoiceDate into datetime format.")
    st.write("5. Removed rows with invalid dates or required numeric values.")

    st.write(f"Rows containing missing values removed: {missing_row_count:,}")
    st.write(f"Rows with invalid dates removed: {invalid_date_count:,}")

    st.info(
        "This notebook workflow keeps transaction quantities and prices as provided. "
        "Returns, cancellations, and negative sales are not automatically removed."
    )

    st.subheader("Cleaned Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)


# ---------------------------------------------------------
# Customer Feature Engineering
# ---------------------------------------------------------
elif active_section == "Customer Feature Engineering":
    st.header("Customer Feature Engineering")

    col1, col2, col3 = st.columns(3)
    col1.metric("Customers", f"{customer_df.shape[0]:,}")
    col2.metric("Features", len(feature_columns))
    col3.metric("Transactions Used", f"{df.shape[0]:,}")

    st.subheader("Customer-level Features")

    st.write(
        "**CustomerSale:** Total customer sales = Quantity × UnitPrice, "
        "summed for each customer."
    )
    st.write(
        "**NumberOfOrders:** Number of unique InvoiceNo values for each customer."
    )
    st.write(
        "**ReorderTime:** Last InvoiceDate minus first InvoiceDate, in days."
    )

    st.info(
        "ReorderTime follows the Jupyter Notebook definition. "
        "It is the first-to-last order date span, not the average gap between every order. "
        "Customers whose orders fall on one date have a value of 0."
    )

    st.subheader("Final Customer Dataset")
    st.dataframe(customer_df.head(), use_container_width=True)

    st.subheader("Customer Dataset Description")
    st.dataframe(
        customer_df[feature_columns].describe().transpose(),
        use_container_width=True
    )

    csv_data = customer_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Customer-level Dataset",
        data=csv_data,
        file_name="online_retail_customer_features.csv",
        mime="text/csv"
    )


# ---------------------------------------------------------
# EDA - Exploratory Data Analysis
# ---------------------------------------------------------
elif active_section == "EDA":
    st.header("EDA - Exploratory Data Analysis")

    analysis_type = st.selectbox(
        "Select Analysis Type",
        [
            "Boxplot Analysis",
            "Histogram Analysis",
            "Correlation Heatmap",
            "Cluster Feature Scatter"
        ],
        key="retail_eda_type"
    )

    if analysis_type == "Boxplot Analysis":
        selected_feature = st.selectbox(
            "Select Feature",
            feature_columns,
            key="retail_box_feature"
        )

        chart = px.box(
            customer_df,
            x=selected_feature,
            title=f"Boxplot of {selected_feature}"
        )
        st.plotly_chart(chart, use_container_width=True)

    elif analysis_type == "Histogram Analysis":
        selected_feature = st.selectbox(
            "Select Feature",
            feature_columns,
            key="retail_hist_feature"
        )

        chart = px.histogram(
            customer_df,
            x=selected_feature,
            nbins=30,
            title=f"{selected_feature} Distribution"
        )
        st.plotly_chart(chart, use_container_width=True)

    elif analysis_type == "Correlation Heatmap":
        corr = customer_df[feature_columns].corr()

        chart = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            title="Customer Feature Correlation"
        )
        st.plotly_chart(chart, use_container_width=True)

    elif analysis_type == "Cluster Feature Scatter":
        chart = px.scatter(
            customer_df,
            x="NumberOfOrders",
            y="CustomerSale",
            hover_data=["CustomerID", "ReorderTime"],
            title="Number of Orders vs Customer Sales"
        )
        st.plotly_chart(chart, use_container_width=True)

    st.subheader("Customer Feature Summary")
    st.dataframe(
        customer_df[feature_columns].describe(),
        use_container_width=True
    )


# ---------------------------------------------------------
# Feature Scaling
# ---------------------------------------------------------
elif active_section == "Feature Scaling":
    st.header("Feature Scaling")

    st.write("Selected Features:", feature_columns)

    st.subheader("Original Feature Data")
    st.dataframe(X.head(), use_container_width=True)

    st.subheader("Scaled Feature Data")
    st.dataframe(X_scaled.head(), use_container_width=True)

    scaled_summary = pd.DataFrame({
        "Feature": feature_columns,
        "Mean After Scaling": X_scaled.mean().values,
        "Standard Deviation After Scaling": X_scaled.std(ddof=0).values
    })

    st.subheader("Scaling Summary")
    st.dataframe(scaled_summary, use_container_width=True)

    st.success(
        "StandardScaler applied to CustomerSale, NumberOfOrders, and ReorderTime."
    )

    st.info(
        "CustomerID is used only to identify customers. It is not included "
        "as a clustering feature."
    )


# ---------------------------------------------------------
# Elbow Method
# ---------------------------------------------------------
elif active_section == "Elbow Method":
    st.header("Elbow Method")

    st.write(
        "The Elbow Method helps choose a suitable number of clusters "
        "by comparing the WCSS (Within-Cluster Sum of Squares)."
    )

    if st.button("Run Elbow Method"):
        wcss = []

        progress = st.progress(0)
        for index, number in enumerate(range(1, 11)):
            model = KMeans(
                n_clusters=number,
                random_state=42,
                n_init=10
            )
            model.fit(X_scaled)
            wcss.append(model.inertia_)
            progress.progress((index + 1) / 10)

        elbow_df = pd.DataFrame({
            "Number of Clusters": list(range(1, 11)),
            "WCSS": wcss
        })

        st.session_state.elbow_results = elbow_df
        st.success("Elbow Method completed!")

    if "elbow_results" in st.session_state:
        elbow_df = st.session_state.elbow_results

        chart = px.line(
            elbow_df,
            x="Number of Clusters",
            y="WCSS",
            markers=True,
            title="Elbow Method - WCSS"
        )
        st.plotly_chart(chart, use_container_width=True)

        st.dataframe(elbow_df, use_container_width=True)

        st.info(
            "Look for the point where the WCSS reduction starts slowing down. "
            "The notebook uses 3 clusters for K-Means."
        )
    else:
        st.info("Click 'Run Elbow Method' to calculate WCSS.")


# ---------------------------------------------------------
# K-Means Clustering
# ---------------------------------------------------------
elif active_section == "K-Means Clustering":
    st.header("K-Means Clustering")

    st.write("K-Means groups customers into the selected number of clusters.")

    if st.button("Run K-Means Clustering"):
        kmeans_model = KMeans(
            n_clusters=int(kmeans_clusters),
            random_state=42,
            n_init=10
        )

        kmeans_labels = kmeans_model.fit_predict(X_scaled)

        kmeans_df = customer_df.copy()
        kmeans_df["Cluster"] = kmeans_labels

        st.session_state.kmeans_model = kmeans_model
        st.session_state.kmeans_df = kmeans_df
        st.session_state.kmeans_cluster_count = int(kmeans_clusters)
        st.session_state.saved_kmeans_clusters = int(kmeans_clusters)

        st.success("K-Means clustering completed!")

    if "kmeans_df" in st.session_state:
        kmeans_df = st.session_state.kmeans_df

        st.subheader("K-Means Customer Clusters")
        st.dataframe(kmeans_df.head(), use_container_width=True)

        show_cluster_scatter(
            kmeans_df,
            "Cluster",
            "K-Means Customer Clusters"
        )

        st.subheader("Number of Customers in Each Cluster")
        counts = (
            kmeans_df["Cluster"]
            .value_counts()
            .sort_index()
            .reset_index()
        )
        counts.columns = ["Cluster", "Customer Count"]

        chart = px.bar(
            counts,
            x="Cluster",
            y="Customer Count",
            title="K-Means Cluster Customer Count"
        )
        st.plotly_chart(chart, use_container_width=True)

        show_cluster_profile(kmeans_df, "Cluster")

    else:
        st.info("Select the number of clusters and click 'Run K-Means Clustering'.")


# ---------------------------------------------------------
# DBSCAN Clustering
# ---------------------------------------------------------
elif active_section == "DBSCAN Clustering":
    st.header("DBSCAN Clustering")

    st.write(
        "DBSCAN groups customers based on data-point density. "
        "It can also mark unusual points as noise (cluster -1)."
    )

    if st.button("Run DBSCAN Clustering"):
        dbscan_model = DBSCAN(
            eps=float(dbscan_eps),
            min_samples=int(dbscan_min_samples)
        )

        dbscan_labels = dbscan_model.fit_predict(X_scaled)

        dbscan_df = customer_df.copy()
        dbscan_df["DBSCAN_Cluster"] = dbscan_labels

        st.session_state.dbscan_model = dbscan_model
        st.session_state.dbscan_df = dbscan_df
        st.session_state.dbscan_eps_used = float(dbscan_eps)
        st.session_state.dbscan_min_samples_used = int(dbscan_min_samples)
        st.session_state.saved_dbscan_settings = (
            float(dbscan_eps), int(dbscan_min_samples)
        )

        st.success("DBSCAN clustering completed!")

    if "dbscan_df" in st.session_state:
        dbscan_df = st.session_state.dbscan_df

        st.subheader("DBSCAN Cluster Results")
        st.dataframe(dbscan_df.head(), use_container_width=True)

        show_cluster_scatter(
            dbscan_df,
            "DBSCAN_Cluster",
            "DBSCAN Customer Clusters"
        )

        st.subheader("Number of Customers in Each DBSCAN Cluster")
        counts = (
            dbscan_df["DBSCAN_Cluster"]
            .value_counts()
            .sort_index()
            .reset_index()
        )
        counts.columns = ["DBSCAN Cluster", "Customer Count"]

        chart = px.bar(
            counts,
            x="DBSCAN Cluster",
            y="Customer Count",
            title="DBSCAN Cluster Customer Count"
        )
        st.plotly_chart(chart, use_container_width=True)

        st.write("Cluster -1 represents noise points.")
        show_cluster_profile(dbscan_df, "DBSCAN_Cluster")

    else:
        st.info("Set DBSCAN parameters and click 'Run DBSCAN Clustering'.")


# ---------------------------------------------------------
# Hierarchical Clustering
# ---------------------------------------------------------
elif active_section == "Hierarchical Clustering":
    st.header("Hierarchical Clustering")

    st.write(
        "Agglomerative Clustering starts with individual customers "
        "and joins them into larger groups."
    )

    if st.button("Run Hierarchical Clustering"):
        hierarchical_model = AgglomerativeClustering(
            n_clusters=int(hierarchical_clusters)
        )

        hierarchical_labels = hierarchical_model.fit_predict(X_scaled)

        hierarchical_df = customer_df.copy()
        hierarchical_df["HC_Cluster"] = hierarchical_labels

        st.session_state.hierarchical_model = hierarchical_model
        st.session_state.hierarchical_df = hierarchical_df
        st.session_state.hierarchical_cluster_count = int(hierarchical_clusters)
        st.session_state.saved_hierarchical_clusters = int(hierarchical_clusters)

        st.success("Hierarchical clustering completed!")

    if "hierarchical_df" in st.session_state:
        hierarchical_df = st.session_state.hierarchical_df

        st.subheader("Hierarchical Cluster Results")
        st.dataframe(hierarchical_df.head(), use_container_width=True)

        show_cluster_scatter(
            hierarchical_df,
            "HC_Cluster",
            "Hierarchical Customer Clusters"
        )

        st.subheader("Number of Customers in Each Cluster")
        counts = (
            hierarchical_df["HC_Cluster"]
            .value_counts()
            .sort_index()
            .reset_index()
        )
        counts.columns = ["HC Cluster", "Customer Count"]

        chart = px.bar(
            counts,
            x="HC Cluster",
            y="Customer Count",
            title="Hierarchical Cluster Customer Count"
        )
        st.plotly_chart(chart, use_container_width=True)

        show_cluster_profile(hierarchical_df, "HC_Cluster")

    else:
        st.info("Select the number of clusters and click 'Run Hierarchical Clustering'.")


# ---------------------------------------------------------
# Dendrogram
# ---------------------------------------------------------
elif active_section == "Dendrogram":
    st.header("Hierarchical Clustering - Dendrogram")

    st.write(
        "A dendrogram displays how individual customer records are joined "
        "step-by-step in hierarchical clustering."
    )

    st.info(
        "The full customer dataset is used to calculate the linkage matrix. "
        "The chart is truncated to the final 40 branches so it remains readable."
    )

    if st.button("Generate Dendrogram"):
        with st.spinner("Generating dendrogram linkage..."):
            linkage_matrix = linkage(
                X_scaled,
                method="ward"
            )

        st.session_state.linkage_matrix = linkage_matrix
        st.success("Dendrogram linkage generated!")

    if "linkage_matrix" in st.session_state:
        fig, ax = plt.subplots(figsize=(14, 6))

        dendrogram(
            st.session_state.linkage_matrix,
            truncate_mode="lastp",
            p=40,
            show_contracted=True,
            leaf_rotation=90,
            leaf_font_size=8,
            ax=ax
        )

        ax.set_title("Hierarchical Clustering Dendrogram")
        ax.set_xlabel("Customer Groups")
        ax.set_ylabel("Distance")

        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

    else:
        st.info("Click 'Generate Dendrogram' to create the chart.")


# ---------------------------------------------------------
# Cluster Analysis
# ---------------------------------------------------------
elif active_section == "Cluster Analysis":
    st.header("Cluster Analysis")

    available_clusters = []

    if "kmeans_df" in st.session_state:
        available_clusters.append("K-Means")

    if "dbscan_df" in st.session_state:
        available_clusters.append("DBSCAN")

    if "hierarchical_df" in st.session_state:
        available_clusters.append("Hierarchical")

    if not available_clusters:
        st.info(
            "Run K-Means, DBSCAN, or Hierarchical Clustering first "
            "to view cluster analysis."
        )
    else:
        selected_algorithm = st.selectbox(
            "Select Clustering Algorithm",
            available_clusters,
            key="cluster_analysis_algorithm"
        )

        if selected_algorithm == "K-Means":
            analysis_df = st.session_state.kmeans_df
            cluster_column = "Cluster"

        elif selected_algorithm == "DBSCAN":
            analysis_df = st.session_state.dbscan_df
            cluster_column = "DBSCAN_Cluster"

        else:
            analysis_df = st.session_state.hierarchical_df
            cluster_column = "HC_Cluster"

        st.subheader(f"{selected_algorithm} Cluster Distribution")
        counts = (
            analysis_df[cluster_column]
            .value_counts()
            .sort_index()
            .reset_index()
        )
        counts.columns = ["Cluster", "Customer Count"]

        col1, col2 = st.columns(2)

        with col1:
            chart = px.bar(
                counts,
                x="Cluster",
                y="Customer Count",
                title="Customers per Cluster"
            )
            st.plotly_chart(chart, use_container_width=True)

        with col2:
            chart = px.pie(
                counts,
                names="Cluster",
                values="Customer Count",
                title="Cluster Share"
            )
            st.plotly_chart(chart, use_container_width=True)

        show_cluster_profile(analysis_df, cluster_column)

        st.subheader("Clustered Customer Records")
        st.dataframe(analysis_df.head(20), use_container_width=True)


# ---------------------------------------------------------
# New Customer Segment
# K-Means supports predict() for new scaled customer features.
# DBSCAN and AgglomerativeClustering do not provide native predict().
# ---------------------------------------------------------
elif active_section == "New Customer Segment":
    st.header("New Customer Segment using K-Means")

    if "kmeans_model" not in st.session_state:
        st.warning("First run K-Means Clustering.")
    else:
        st.write(
            "Enter customer-level values to find the nearest K-Means cluster. "
            "Use the same feature definitions as the customer dataset."
        )

        with st.form("new_customer_segment_form"):
            col1, col2, col3 = st.columns(3)

            customer_sale = col1.number_input(
                "Customer Sale",
                min_value=float(customer_df["CustomerSale"].min()),
                max_value=float(customer_df["CustomerSale"].max()),
                value=float(customer_df["CustomerSale"].median()),
                step=10.0
            )

            number_of_orders = col2.number_input(
                "Number of Orders",
                min_value=1,
                max_value=int(customer_df["NumberOfOrders"].max()),
                value=max(1, int(customer_df["NumberOfOrders"].median())),
                step=1
            )

            reorder_time = col3.number_input(
                "Reorder Time (Days)",
                min_value=0,
                max_value=int(customer_df["ReorderTime"].max()),
                value=int(customer_df["ReorderTime"].median()),
                step=1
            )

            predict_segment = st.form_submit_button("Find Customer Segment")

        if predict_segment:
            new_customer = pd.DataFrame([{
                "CustomerSale": customer_sale,
                "NumberOfOrders": number_of_orders,
                "ReorderTime": reorder_time
            }])

            new_customer_scaled = scaler.transform(new_customer[feature_columns])

            predicted_cluster = st.session_state.kmeans_model.predict(
                new_customer_scaled
            )[0]

            st.success(f"Customer belongs to K-Means Cluster {predicted_cluster}")

            st.caption(
                "Cluster numbers are group identifiers. A higher cluster number "
                "does not automatically mean a better customer."
            )


# ---------------------------------------------------------
# Download Results
# ---------------------------------------------------------
elif active_section == "Download Results":
    st.header("Download Results")

    st.subheader("Download Customer-level Dataset")
    customer_csv = customer_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Customer Features CSV",
        data=customer_csv,
        file_name="online_retail_customer_features.csv",
        mime="text/csv"
    )

    st.subheader("Download Clustered Customer Data")

    clustered_df = customer_df.copy()
    has_cluster = False

    if "kmeans_df" in st.session_state:
        clustered_df = clustered_df.merge(
            st.session_state.kmeans_df[["CustomerID", "Cluster"]],
            on="CustomerID",
            how="left"
        )
        has_cluster = True

    if "dbscan_df" in st.session_state:
        clustered_df = clustered_df.merge(
            st.session_state.dbscan_df[["CustomerID", "DBSCAN_Cluster"]],
            on="CustomerID",
            how="left"
        )
        has_cluster = True

    if "hierarchical_df" in st.session_state:
        clustered_df = clustered_df.merge(
            st.session_state.hierarchical_df[["CustomerID", "HC_Cluster"]],
            on="CustomerID",
            how="left"
        )
        has_cluster = True

    if has_cluster:
        cluster_csv = clustered_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Customer Cluster Results CSV",
            data=cluster_csv,
            file_name="online_retail_customer_clusters.csv",
            mime="text/csv"
        )
    else:
        st.info("Run at least one clustering algorithm to download cluster results.")

    st.subheader("Download Trained Clustering Models")

    if "kmeans_model" in st.session_state:
        kmeans_package = {
            "model": st.session_state.kmeans_model,
            "scaler": scaler,
            "feature_columns": feature_columns,
            "algorithm": "K-Means"
        }

        st.download_button(
            "Download K-Means Model",
            data=pickle.dumps(kmeans_package),
            file_name="kmeans_customer_segmentation.pkl",
            mime="application/octet-stream"
        )

    if "dbscan_model" in st.session_state:
        dbscan_package = {
            "model": st.session_state.dbscan_model,
            "scaler": scaler,
            "feature_columns": feature_columns,
            "algorithm": "DBSCAN"
        }

        st.download_button(
            "Download DBSCAN Model",
            data=pickle.dumps(dbscan_package),
            file_name="dbscan_customer_segmentation.pkl",
            mime="application/octet-stream"
        )

    if "hierarchical_model" in st.session_state:
        hierarchical_package = {
            "model": st.session_state.hierarchical_model,
            "scaler": scaler,
            "feature_columns": feature_columns,
            "algorithm": "Agglomerative Clustering"
        }

        st.download_button(
            "Download Hierarchical Model",
            data=pickle.dumps(hierarchical_package),
            file_name="hierarchical_customer_segmentation.pkl",
            mime="application/octet-stream"
        )

    st.info(
        "K-Means supports assigning a new customer using predict(). "
        "DBSCAN and AgglomerativeClustering are saved for reference and "
        "do not provide a native predict() method in this workflow."
    )
