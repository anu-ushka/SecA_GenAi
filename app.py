import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import seaborn as sns
import matplotlib.pyplot as plt
from ml_logic import StudentPerformanceML
import os

# Page Config
st.set_page_config(page_title="EduAnalytics Pro", page_icon="🎓", layout="wide")

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .sidebar .sidebar-content {
        background-image: linear-gradient(#2e3b4e, #2e3b4e);
        color: white;
    }
    h1, h2, h3 {
        color: #1e293b;
    }
    </style>
    """, unsafe_allow_html=True)

# Helper function to load data
def load_data(file):
    df = pd.read_csv(file)
    return df

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'ml_engine' not in st.session_state:
    st.session_state.ml_engine = None

st.title("🎓 EduAnalytics Pro: Student Performance Dashboard")
st.markdown("---")

# Sidebar
st.sidebar.title("Configuration")
uploaded_file = st.sidebar.file_uploader("Upload Student CSV", type=["csv"])

if uploaded_file is not None:
    st.session_state.df = load_data(uploaded_file)
    st.session_state.ml_engine = StudentPerformanceML(st.session_state.df)
    st.session_state.ml_engine.clean_data()
    st.sidebar.success("File Uploaded Successfully!")

view_option = st.sidebar.radio("View Data", ["Dashboard", "Raw Dataset", "Cleaned Dataset"])

if st.session_state.df is not None:
    df = st.session_state.df
    ml_engine = st.session_state.ml_engine
    cleaned_df = ml_engine.processed_df

    if view_option == "Raw Dataset":
        st.subheader("Raw Dataset View")
        st.dataframe(df)
    
    elif view_option == "Cleaned Dataset":
        st.subheader("Cleaned Dataset View")
        st.dataframe(cleaned_df)
    
    else:
        # Main Dashboard
        
        # 1. Summary Stats (Metric Cards)
        st.subheader("📊 Performance Overview")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Students", len(df))
        m2.metric("Avg Math Score", f"{df['MathScore'].mean():.1f}")
        m3.metric("Avg Reading Score", f"{df['ReadingScore'].mean():.1f}")
        m4.metric("Avg Writing Score", f"{df['WritingScore'].mean():.1f}")
        
        st.markdown("---")
        
        # 2. Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("### Score Distributions")
            fig_hist = px.histogram(cleaned_df, x="StudentPerformanceScore", nbins=20, 
                                    title="Distribution of Performance Scores",
                                    color_discrete_sequence=['#6366f1'])
            st.plotly_chart(fig_hist, use_container_width=True)
            
            st.write("### Outlier Analysis")
            score_type = st.selectbox("Select Score for Boxplot", 
                                     ["MathScore", "ReadingScore", "WritingScore", "WklyStudyHours", "NrSiblings"])
            fig_box = px.box(cleaned_df, y=score_type, points="all", title=f"Boxplot for {score_type}",
                             color_discrete_sequence=['#8b5cf6'])
            st.plotly_chart(fig_box, use_container_width=True)

        with col2:
            st.write("### Pass/Fail Ratio")
            pass_counts = cleaned_df['PassStatus'].value_counts()
            fig_pie = px.pie(values=pass_counts.values, names=['Pass', 'Fail'] if 1 in pass_counts.index else ['Fail', 'Pass'],
                             title="Pass/Fail Distribution",
                             color_discrete_sequence=['#10b981', '#ef4444'],
                             hole=0.4)
            st.plotly_chart(fig_pie, use_container_width=True)
            
            st.write("### Feature Correlations")
            corr = cleaned_df.select_dtypes(include=[np.number]).corr()
            fig_heatmap = px.imshow(corr, text_auto=True, aspect="auto", title="Feature Correlation Heatmap",
                                   color_continuous_scale='Viridis')
            st.plotly_chart(fig_heatmap, use_container_width=True)

        st.markdown("---")
        
        # 3. ML Predictions Section
        st.header("🤖 Machine Learning Insights")
        model_choice = st.selectbox("Choose Model to Analyze", 
                                    ["Linear Regression (Performance Prediction)", 
                                     "Logistic Regression (Pass/Fail Classification)", 
                                     "K-Means Clustering (Learner Categorization)"])
        
        with st.expander("View Model Analysis", expanded=True):
            if "Linear Regression" in model_choice:
                metrics, y_test, y_pred = ml_engine.run_linear_regression()
                c1, c2, c3 = st.columns(3)
                c1.metric("R² Score", f"{metrics['R2']:.3f}")
                c2.metric("MAE", f"{metrics['MAE']:.3f}")
                c3.metric("RMSE", f"{metrics['RMSE']:.3f}")
                
                # Comparison plot
                compare_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred}).head(50)
                fig_compare = px.line(compare_df, title="Actual vs Predicted Performance Scores (First 50 Samples)")
                st.plotly_chart(fig_compare, use_container_width=True)
                
            elif "Logistic Regression" in model_choice:
                metrics, y_test, y_pred = ml_engine.run_logistic_regression()
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Accuracy", f"{metrics['Accuracy']:.3f}")
                c2.metric("Precision", f"{metrics['Precision']:.3f}")
                c3.metric("Recall", f"{metrics['Recall']:.3f}")
                c4.metric("F1-Score", f"{metrics['F1']:.3f}")
                
                # Confusion Matrix Heatmap
                st.write("### Confusion Matrix")
                z = metrics['ConfusionMatrix']
                x = ['Predicted Fail', 'Predicted Pass']
                y = ['Actual Fail', 'Actual Pass']
                fig_cm = ff.create_annotated_heatmap(z, x=x, y=y, colorscale='Blues')
                st.plotly_chart(fig_cm, use_container_width=True)
                
            elif "K-Means Clustering" in model_choice:
                clustered_df = ml_engine.run_kmeans()
                st.write("### Learner Categories")
                
                # Cluster profiles
                profiles = clustered_df.groupby('LearnerCategory').agg({
                    'StudentPerformanceScore': 'mean',
                    'WklyStudyHours': 'mean'
                }).reset_index()
                
                # Assign meaningful names based on scores
                profiles = profiles.sort_values(by='StudentPerformanceScore')
                category_map = {profiles.iloc[0]['LearnerCategory']: "Needs Attention",
                                profiles.iloc[1]['LearnerCategory']: "Steady Performer",
                                profiles.iloc[2]['LearnerCategory']: "High Achiever"}
                
                clustered_df['CategoryName'] = clustered_df['LearnerCategory'].map(category_map)
                
                col_a, col_b = st.columns([1, 2])
                with col_a:
                    st.write("#### Cluster Profiles (Averages)")
                    st.table(profiles.merge(pd.DataFrame({'LearnerCategory': list(category_map.keys()), 
                                                          'Label': list(category_map.values())}), 
                                            on='LearnerCategory'))
                
                with col_b:
                    fig_cluster = px.scatter(clustered_df, x="WklyStudyHours", y="StudentPerformanceScore", 
                                            color="CategoryName", title="Learner Clusters: Performance vs Study Hours",
                                            color_discrete_map={"High Achiever": "#10b981", "Steady Performer": "#6366f1", "Needs Attention": "#ef4444"})
                    st.plotly_chart(fig_cluster, use_container_width=True)

        st.markdown("---")
        
        # 4. Insights / Recommendations
        st.header("💡 Insights & Recommendations")
        
        # Highlight At-Risk
        at_risk = cleaned_df[cleaned_df['StudentPerformanceScore'] < 55]
        if not at_risk.empty:
            st.warning(f"⚠️ **Alert:** {len(at_risk)} students are currently at risk (Score < 55).")
            with st.expander("Click to see list of at-risk students"):
                st.table(at_risk[['MathScore', 'ReadingScore', 'WritingScore', 'StudentPerformanceScore']].reset_index())
        else:
            st.success("✅ No students are currently in the high-risk performance category.")

        # Recommendations based on categories
        st.write("### 📝 Study Recommendations")
        rec_col1, rec_col2, rec_col3 = st.columns(3)
        
        with rec_col1:
            st.info("**For Needs Attention:**\n- Mandatory tutoring sessions\n- Focus on foundation concepts\n- Weekly progress check-ins")
        with rec_col2:
            st.info("**For Steady Performers:**\n- Encourage peer group studies\n- Increase study hours by 20%\n- Provide advanced worksheets")
        with rec_col3:
            st.info("**For High Achievers:**\n- Mentorship opportunities\n- Complex project-based learning\n- Exam preparation for scholarships")

else:
    st.info("Please upload a CSV file in the sidebar to get started.")
    st.markdown("""
    ### Expected CSV Format:
    - MathScore, ReadingScore, WritingScore (0-100)
    - WklyStudyHours, NrSiblings
    - ParentEduc, PracticeSport, etc.
    """)
    
    if st.button("Generate & Use Sample Data"):
        from generate_sample_data import generate_sample_csv
        generate_sample_csv('dataset/student_performance.csv')
        st.session_state.df = load_data('dataset/student_performance.csv')
        st.session_state.ml_engine = StudentPerformanceML(st.session_state.df)
        st.session_state.ml_engine.clean_data()
        st.rerun()
