"""
Streamlit Web Application for Titanic Survival Prediction
Interactive UI for predictions, filtering, and visualization
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shap
import base64
from pathlib import Path

import config
from preprocessing import TitanicDataProcessor

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_processor():
    """Load the trained model and data processor"""
    try:
        model_data = joblib.load(config.BEST_MODEL_FILE)
        processor = TitanicDataProcessor()
        processor.load()
        return model_data['model'], model_data['model_name'], processor
    except FileNotFoundError:
        st.error("Model not found! Please train the model first by running train_models.py")
        return None, None, None


@st.cache_data
def load_data():
    """Load the original and processed data"""
    try:
        train_df = pd.read_csv(config.TRAIN_FILE)
        test_df = pd.read_csv(config.TEST_FILE)
        return train_df, test_df
    except FileNotFoundError:
        st.error("Data files not found!")
        return None, None


def preprocess_input(input_data, processor):
    """Preprocess user input for prediction"""
    # Create a DataFrame
    df = pd.DataFrame([input_data])
    
    # Process the data
    processed_df = processor.process(df, is_train=False)
    
    # Ensure all expected features are present
    expected_features = processor.feature_names
    for feature in expected_features:
        if feature not in processed_df.columns:
            processed_df[feature] = 0
    
    # Reorder columns to match training
    processed_df = processed_df[expected_features]
    
    return processed_df


def create_prediction_form():
    """Create form for single passenger prediction"""
    st.markdown('<p class="sub-header">🎫 Single Passenger Prediction</p>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        pclass = st.selectbox("Passenger Class", [1, 2, 3], help="1 = First Class, 2 = Second Class, 3 = Third Class")
        sex = st.selectbox("Gender", ["male", "female"])
        age = st.slider("Age", 0, 100, 30)
        
    with col2:
        sibsp = st.number_input("Number of Siblings/Spouses", 0, 10, 0)
        parch = st.number_input("Number of Parents/Children", 0, 10, 0)
        fare = st.number_input("Fare", 0.0, 600.0, 50.0)
        
    with col3:
        embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"], 
                                help="S = Southampton, C = Cherbourg, Q = Queenstown")
        name = st.text_input("Name (Optional)", "John Doe")
        ticket = st.text_input("Ticket Number (Optional)", "A/5 21171")
        cabin = st.text_input("Cabin (Optional)", "")
    
    if st.button("🔮 Predict Survival", type="primary"):
        input_data = {
            'PassengerId': 0,
            'Pclass': pclass,
            'Name': name,
            'Sex': sex,
            'Age': age,
            'SibSp': sibsp,
            'Parch': parch,
            'Ticket': ticket,
            'Fare': fare,
            'Cabin': cabin if cabin else 'Unknown',
            'Embarked': embarked
        }
        
        return input_data
    
    return None


def display_prediction_result(prediction, probability, input_data):
    """Display prediction results in an attractive format"""
    st.markdown('<p class="sub-header">📊 Prediction Results</p>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    survival_status = "Survived ✅" if prediction == 1 else "Did Not Survive ❌"
    survival_prob = probability[1] * 100
    
    with col1:
        st.metric(
            label="Prediction",
            value=survival_status,
            delta=None
        )
    
    with col2:
        st.metric(
            label="Survival Probability",
            value=f"{survival_prob:.1f}%",
            delta=None
        )
    
    with col3:
        confidence = max(probability) * 100
        st.metric(
            label="Confidence",
            value=f"{confidence:.1f}%",
            delta=None
        )
    
    # Probability visualization
    fig = go.Figure(go.Bar(
        x=['Did Not Survive', 'Survived'],
        y=[probability[0] * 100, probability[1] * 100],
        marker_color=['#ff4b4b', '#21c354'],
        text=[f'{probability[0]*100:.1f}%', f'{probability[1]*100:.1f}%'],
        textposition='auto',
    ))
    
    fig.update_layout(
        title='Survival Probability Breakdown',
        yaxis_title='Probability (%)',
        height=400,
        showlegend=False
    )
    
    st.plotly_chart(fig, config={"responsive": True}, use_container_width=True)
    
    # Display input summary
    with st.expander("📋 Passenger Details"):
        details_col1, details_col2 = st.columns(2)
        
        with details_col1:
            st.write(f"**Name:** {input_data.get('Name', 'N/A')}")
            st.write(f"**Class:** {input_data['Pclass']}")
            st.write(f"**Gender:** {input_data['Sex']}")
            st.write(f"**Age:** {input_data['Age']}")
        
        with details_col2:
            st.write(f"**Siblings/Spouses:** {input_data['SibSp']}")
            st.write(f"**Parents/Children:** {input_data['Parch']}")
            st.write(f"**Fare:** ${input_data['Fare']:.2f}")
            st.write(f"**Embarked:** {input_data['Embarked']}")


def eda_visualizations(train_df):
    """Display exploratory data analysis visualizations"""
    st.markdown('<p class="sub-header">📊 Exploratory Data Analysis</p>', unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Survival Analysis", "Feature Distributions", "Correlations"])
    
    with tab1:
        st.markdown("### Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Passengers", len(train_df))
        with col2:
            st.metric("Survived", (train_df['Survived'] == 1).sum())
        with col3:
            st.metric("Did Not Survive", (train_df['Survived'] == 0).sum())
        with col4:
            survival_rate = (train_df['Survived'].mean() * 100)
            st.metric("Overall Survival Rate", f"{survival_rate:.1f}%")
        
        # Missing values
        st.markdown("### Missing Values")
        missing = train_df.isnull().sum()
        missing = missing[missing > 0].sort_values(ascending=False)
        
        if len(missing) > 0:
            fig = px.bar(
                x=missing.index,
                y=missing.values,
                labels={'x': 'Feature', 'y': 'Missing Count'},
                title='Missing Values by Feature'
            )
            st.plotly_chart(fig, config={"responsive": True}, use_container_width=True)
    
    with tab2:
        st.markdown("### Survival Rates by Different Features")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Survival by Class
            survival_by_class = train_df.groupby(['Pclass', 'Survived']).size().unstack()
            survival_rate = survival_by_class[1] / (survival_by_class[0] + survival_by_class[1]) * 100
            
            fig = px.bar(
                x=survival_rate.index,
                y=survival_rate.values,
                labels={'x': 'Passenger Class', 'y': 'Survival Rate (%)'},
                title='Survival Rate by Class',
                color=survival_rate.values,
                color_continuous_scale='RdYlGn'
            )
            st.plotly_chart(fig, config={"responsive": True}, use_container_width=True)
        
        with col2:
            # Survival by Gender
            survival_by_sex = train_df.groupby(['Sex', 'Survived']).size().unstack()
            
            fig = px.bar(
                survival_by_sex,
                barmode='group',
                labels={'value': 'Count', 'Sex': 'Gender'},
                title='Survival Count by Gender'
            )
            st.plotly_chart(fig, config={"responsive": True}, use_container_width=True)
        
        # Survival by Age
        fig = px.histogram(
            train_df,
            x='Age',
            color='Survived',
            nbins=30,
            title='Age Distribution by Survival',
            labels={'Survived': 'Survived'},
            color_discrete_map={0: 'red', 1: 'green'}
        )
        st.plotly_chart(fig, config={"responsive": True}, use_container_width=True)
    
    with tab3:
        st.markdown("### Feature Distributions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Fare distribution
            fig = px.box(
                train_df,
                x='Pclass',
                y='Fare',
                color='Survived',
                title='Fare Distribution by Class and Survival'
            )
            st.plotly_chart(fig, config={"responsive": True}, use_container_width=True)
        
        with col2:
            # Age distribution by class
            fig = px.violin(
                train_df,
                x='Pclass',
                y='Age',
                color='Survived',
                title='Age Distribution by Class and Survival',
                box=True
            )
            st.plotly_chart(fig, config={"responsive": True}, use_container_width=True)
    
    with tab4:
        st.markdown("### Feature Correlations")
        
        # Select numeric columns
        numeric_df = train_df.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr()
        
        fig = px.imshow(
            corr_matrix,
            title='Feature Correlation Heatmap',
            color_continuous_scale='RdBu',
            aspect='auto'
        )
        st.plotly_chart(fig, config={"responsive": True}, use_container_width=True)


def model_explainability_page(model, train_df, test_df):
    """Display simplified model explainability section"""
    st.markdown('<p class="sub-header">🔍 Model Explainability</p>', unsafe_allow_html=True)
    
    st.markdown("""
    Understanding which features are most important for the model's predictions.
    """)
    
    # Load processed data
    try:
        X_train = pd.read_csv(config.PROCESSED_DATA_DIR / 'X_train.csv')
    except FileNotFoundError:
        st.error("Processed data not found. Please run: python run_pipeline.py")
        return
    
    tab1, tab2 = st.tabs(["Feature Importance", "About"])
    
    with tab1:
        st.markdown("### 📊 Feature Importance")
        st.markdown("Which features have the most impact on survival predictions?")
        
        # Get feature importance based on model type
        if hasattr(model, 'feature_importances_'):
            # Tree-based models (Random Forest, Gradient Boosting)
            importances = model.feature_importances_
            importance_type = "Model-based"
            
        elif hasattr(model, 'coef_'):
            # Linear models (Logistic Regression)
            coefs = model.coef_[0] if len(model.coef_.shape) > 1 else model.coef_
            importances = np.abs(coefs)
            importance_type = "Coefficient-based"
            
        else:
            # For other models like SVM, use permutation importance
            st.info("Calculating feature importance for this model type...")
            from sklearn.inspection import permutation_importance
            
            # Use a sample for faster computation
            X_sample = X_train.sample(min(200, len(X_train)), random_state=42)
            y_sample = pd.read_csv(config.PROCESSED_DATA_DIR / 'y_train.csv')['Survived'].iloc[X_sample.index]
            
            perm_importance = permutation_importance(
                model, X_sample, y_sample, 
                n_repeats=10, random_state=42, n_jobs=-1
            )
            importances = perm_importance.importances_mean
            importance_type = "Permutation-based"
        
        # Create dataframe
        feature_importance = pd.DataFrame({
            'Feature': X_train.columns,
            'Importance': importances
        }).sort_values('Importance', ascending=True).tail(15)
        
        # Create plot
        fig = go.Figure(go.Bar(
            x=feature_importance['Importance'],
            y=feature_importance['Feature'],
            orientation='h',
            marker=dict(
                color=feature_importance['Importance'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Impact")
            ),
            text=feature_importance['Importance'].round(4),
            textposition='auto'
        ))
        
        fig.update_layout(
            title=f'Top 15 Most Important Features ({importance_type})',
            xaxis_title='Importance Score',
            yaxis_title='Features',
            height=600,
            width=900
        )
        
        st.plotly_chart(fig, config={"responsive": True}, use_container_width=True)
        
        st.success(f"""
        **Key Insights:**
        - **{feature_importance.iloc[-1]['Feature']}** is the most important feature
        - **{feature_importance.iloc[-2]['Feature']}** is the second most important
        - These features have the strongest influence on survival predictions
        """)
        
        # Feature interpretation
        st.markdown("### 💡 Feature Interpretation")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Common Important Features:**
            - **Sex**: Gender (female had higher survival)
            - **Pclass**: Passenger class (1st > 2nd > 3rd)
            - **Age**: Age in years (children survived more)
            - **Fare**: Ticket price (proxy for wealth)
            - **FamilySize**: Total family members aboard
            """)
        
        with col2:
            st.markdown("""
            **Engineered Features:**
            - **Title**: Extracted from name (Mr, Mrs, Miss, etc.)
            - **IsAlone**: Whether traveling alone
            - **AgeGroup**: Age categories
            - **FareGroup**: Fare categories
            - **Age_Class**: Interaction between age and class
            """)
    
    with tab2:
        st.markdown("### 📚 About Feature Importance")
        
        st.markdown("""
        #### What is Feature Importance?
        Feature importance tells us which features (passenger characteristics) the model 
        relies on most when making predictions.
        
        #### How to Read the Chart:
        - **Longer bars** = More important features
        - **Top features** have the strongest influence on predictions
        - **Bottom features** have minimal impact
        
        #### Types of Importance:
        
        **1. Model-based Importance** (Random Forest, Gradient Boosting)
        - Calculated from how much each feature improves the model
        - Fast and built into the model
        
        **2. Coefficient-based Importance** (Logistic Regression)
        - Based on the weight assigned to each feature
        - Shows linear relationships
        
        **3. Permutation-based Importance** (SVM, etc.)
        - Measures accuracy drop when feature is shuffled
        - Works for any model but slower
        
        #### Why It Matters:
        - ✅ **Trust**: Understand what drives predictions
        - ✅ **Insights**: Learn which factors mattered most on the Titanic
        - ✅ **Debugging**: Identify if model learned correct patterns
        - ✅ **Improvement**: Focus on collecting better data for important features
        """)
        
        st.info("""
        **Historical Context:**  
        The Titanic disaster of 1912 showed clear patterns in survival rates:
        - Women and children were prioritized ("Women and children first")
        - First-class passengers had better access to lifeboats
        - Wealthier passengers had cabins closer to the deck
        
        These historical facts should align with the model's important features!
        """)


def main():
    """Main application function"""
    
    # Header
    st.markdown('<h1 class="main-header">🚢 Titanic Survival Prediction System</h1>', unsafe_allow_html=True)
    
    # Load model and data
    model, model_name, processor = load_model_and_processor()
    train_df, test_df = load_data()
    
    if model is None or train_df is None:
        st.stop()
    
    # Display model info
    st.info(f"**Current Model:** {model_name} | **Status:** Ready for Predictions")
    
    # Sidebar
    with st.sidebar:
        st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/f/fd/RMS_Titanic_3.jpg/300px-RMS_Titanic_3.jpg", 
                 width="stretch")
        st.markdown("## Navigation")
        page = st.radio(
            "Select a page:",
            ["🏠 Home", "🔮 Single Prediction", "📊 Data Exploration", "🔍 Model Explainability", "ℹ️ About"]
        )
        
        st.markdown("---")
        st.markdown("### Model Performance")
        
        try:
            model_data = joblib.load(config.BEST_MODEL_FILE)
            results = model_data['results']
            
            st.metric("Accuracy", f"{results['accuracy']:.3f}")
            st.metric("Precision", f"{results['precision']:.3f}")
            st.metric("Recall", f"{results['recall']:.3f}")
            st.metric("F1-Score", f"{results['f1_score']:.3f}")
        except:
            st.write("Performance metrics not available")
    
    # Main content
    if page == "🏠 Home":
        st.markdown("""
        ## Welcome to the Titanic Survival Prediction System! 👋
        
        This application uses machine learning to predict whether a passenger would have survived the Titanic disaster.
        
        ### Features:
        - 🔮 **Single Passenger Prediction**: Get survival predictions for individual passengers
        - 📦 **Batch Predictions**: Process multiple passengers and apply custom filters
        - 📊 **Data Exploration**: Visualize survival patterns and trends
        - 🎯 **Model Explainability**: Understand what factors influence predictions
        
        ### How to Use:
        1. Navigate using the sidebar menu
        2. Enter passenger details or upload data
        3. Get instant predictions with probability scores
        4. Filter and sort results based on your preferences
        
        ### About the Dataset:
        The RMS Titanic sank on April 15, 1912, resulting in the tragic loss of 1502 out of 2224 passengers and crew. 
        This application analyzes various factors including passenger class, age, gender, and fare to predict survival chances.
        """)
        
        # Quick stats
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.info(f"**Training Data**\n\n{len(train_df)} passengers")
        with col2:
            st.info(f"**Test Data**\n\n{len(test_df)} passengers")
        with col3:
            st.info(f"**Model Type**\n\n{model_name}")
    
    elif page == "🔮 Single Prediction":
        input_data = create_prediction_form()
        
        if input_data:
            with st.spinner("Making prediction..."):
                try:
                    # Preprocess
                    processed_input = preprocess_input(input_data, processor)
                    
                    # Debug: Show processed features
                    with st.expander("🔍 Debug: Processed Features"):
                        st.dataframe(processed_input)
                        st.write(f"Shape: {processed_input.shape}")
                        st.write(f"Feature count: {len(processed_input.columns)}")
                    
                    # Predict
                    prediction = model.predict(processed_input)[0]
                    probability = model.predict_proba(processed_input)[0]
                    
                    # Display results
                    display_prediction_result(prediction, probability, input_data)
                    
                except Exception as e:
                    st.error(f"Error making prediction: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
    
    elif page == "📦 Batch Predictions":
        batch_prediction_interface(model, processor, test_df)
    
    elif page == "📊 Data Exploration":
        eda_visualizations(train_df)
    
    elif page == "🔍 Model Explainability":
        model_explainability_page(model, train_df, test_df)
    
    elif page == "ℹ️ About":
        st.markdown("""
        ## About This Project
        
        ### 🎯 Objective
        This project demonstrates an end-to-end machine learning solution for predicting passenger survival 
        on the Titanic using industry-standard practices.
        
        ### 🛠️ Technologies Used
        - **Python**: Core programming language
        - **Pandas & NumPy**: Data manipulation
        - **Scikit-learn**: Machine learning models
        - **Plotly**: Interactive visualizations
        - **Streamlit**: Web application framework
        - **SHAP**: Model explainability
        
        ### 📊 Models Implemented
        - Logistic Regression
        - Random Forest Classifier
        - Gradient Boosting Classifier
        - Support Vector Machine (SVM)
        
        ### 🔍 Key Features
        1. **Data Preprocessing**: Handling missing values, feature engineering
        2. **Model Training**: Multiple algorithms with hyperparameter tuning
        3. **Model Evaluation**: Comprehensive metrics and cross-validation
        4. **Explainability**: SHAP and LIME for understanding predictions
        5. **Interactive UI**: User-friendly interface for predictions
        6. **Filtering & Sorting**: Custom views of predictions
        
        ### 📚 Dataset
        The Titanic dataset from Kaggle containing information about passengers including:
        - Passenger class
        - Name, age, and gender
        - Number of siblings/spouses and parents/children
        - Ticket information and fare
        - Cabin and port of embarkation
        
        ### 👨‍💻 Development
        Built following industry standards with:
        - Modular code architecture
        - Comprehensive documentation
        - Version control ready
        - Scalable design
        
        ---
        
        **Created with ❤️ for Data Science**
        """)


if __name__ == "__main__":
    main()
