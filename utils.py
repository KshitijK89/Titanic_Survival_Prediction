"""
Utility functions for the Titanic Survival Prediction project
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


def create_survival_rate_chart(df, group_by, title):
    """
    Create a survival rate chart grouped by a specific feature
    
    Parameters:
    -----------
    df : DataFrame
        Input dataframe with 'Survived' column
    group_by : str
        Column name to group by
    title : str
        Chart title
        
    Returns:
    --------
    Plotly figure
    """
    survival_data = df.groupby(group_by)['Survived'].agg(['sum', 'count'])
    survival_data['rate'] = survival_data['sum'] / survival_data['count'] * 100
    
    fig = px.bar(
        x=survival_data.index,
        y=survival_data['rate'],
        labels={'x': group_by, 'y': 'Survival Rate (%)'},
        title=title,
        color=survival_data['rate'],
        color_continuous_scale='RdYlGn',
        text=survival_data['rate'].round(1)
    )
    
    fig.update_traces(texttemplate='%{text}%', textposition='outside')
    fig.update_layout(height=500, showlegend=False)
    
    return fig


def create_distribution_plot(df, column, title, color='Survived'):
    """
    Create a distribution plot
    
    Parameters:
    -----------
    df : DataFrame
        Input dataframe
    column : str
        Column to plot
    title : str
        Chart title
    color : str
        Column to use for coloring
        
    Returns:
    --------
    Plotly figure
    """
    fig = px.histogram(
        df,
        x=column,
        color=color,
        title=title,
        marginal='box',
        nbins=30,
        opacity=0.7
    )
    
    fig.update_layout(height=500)
    
    return fig


def create_correlation_heatmap(df, title="Feature Correlation Heatmap"):
    """
    Create a correlation heatmap
    
    Parameters:
    -----------
    df : DataFrame
        Input dataframe with numeric columns
    title : str
        Chart title
        
    Returns:
    --------
    Plotly figure
    """
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    
    fig = px.imshow(
        corr_matrix,
        title=title,
        color_continuous_scale='RdBu',
        aspect='auto',
        text_auto='.2f'
    )
    
    fig.update_layout(height=600, width=800)
    
    return fig


def create_confusion_matrix_plot(cm, labels=['Not Survived', 'Survived'], title='Confusion Matrix'):
    """
    Create a confusion matrix visualization
    
    Parameters:
    -----------
    cm : array-like
        Confusion matrix
    labels : list
        Class labels
    title : str
        Chart title
        
    Returns:
    --------
    Plotly figure
    """
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 16},
        colorscale='Blues',
        showscale=True
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Predicted',
        yaxis_title='Actual',
        height=500,
        width=600
    )
    
    return fig


def create_roc_curve_plot(fpr, tpr, auc_score, model_name='Model'):
    """
    Create ROC curve plot
    
    Parameters:
    -----------
    fpr : array-like
        False positive rates
    tpr : array-like
        True positive rates
    auc_score : float
        Area under curve score
    model_name : str
        Name of the model
        
    Returns:
    --------
    Plotly figure
    """
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        name=f'{model_name} (AUC={auc_score:.3f})',
        line=dict(width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(dash='dash', color='gray')
    ))
    
    fig.update_layout(
        title=f'ROC Curve - {model_name}',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        height=600,
        width=800,
        showlegend=True
    )
    
    return fig


def calculate_metrics(y_true, y_pred, y_pred_proba=None):
    """
    Calculate all classification metrics
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    y_pred_proba : array-like, optional
        Predicted probabilities
        
    Returns:
    --------
    Dictionary of metrics
    """
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                                 f1_score, confusion_matrix, roc_auc_score)
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred),
        'confusion_matrix': confusion_matrix(y_true, y_pred)
    }
    
    if y_pred_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
    
    return metrics


def print_metrics(metrics, model_name='Model'):
    """
    Print metrics in a formatted way
    
    Parameters:
    -----------
    metrics : dict
        Dictionary of metrics
    model_name : str
        Name of the model
    """
    print(f"\n{'='*50}")
    print(f"  {model_name} Performance Metrics")
    print('='*50)
    
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    
    if 'roc_auc' in metrics:
        print(f"ROC AUC:   {metrics['roc_auc']:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(metrics['confusion_matrix'])
    print('='*50)


def create_feature_importance_plot(feature_names, importances, title='Feature Importance', top_n=15):
    """
    Create feature importance plot
    
    Parameters:
    -----------
    feature_names : list
        List of feature names
    importances : array-like
        Feature importance values
    title : str
        Chart title
    top_n : int
        Number of top features to display
        
    Returns:
    --------
    Plotly figure
    """
    # Create dataframe
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=True).tail(top_n)
    
    # Create plot
    fig = go.Figure(go.Bar(
        x=importance_df['Importance'],
        y=importance_df['Feature'],
        orientation='h',
        marker=dict(
            color=importance_df['Importance'],
            colorscale='Viridis',
            showscale=True
        ),
        text=importance_df['Importance'].round(3),
        textposition='auto'
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Importance',
        yaxis_title='Features',
        height=max(400, top_n * 30),
        width=900
    )
    
    return fig


def create_age_distribution_by_class(df, title='Age Distribution by Class and Survival'):
    """
    Create age distribution plot by class
    
    Parameters:
    -----------
    df : DataFrame
        Input dataframe
    title : str
        Chart title
        
    Returns:
    --------
    Plotly figure
    """
    fig = px.violin(
        df,
        x='Pclass',
        y='Age',
        color='Survived',
        box=True,
        title=title,
        labels={'Pclass': 'Passenger Class', 'Age': 'Age (years)'},
        color_discrete_map={0: 'red', 1: 'green'}
    )
    
    fig.update_layout(height=500)
    
    return fig


def create_fare_vs_survival_plot(df, title='Fare Distribution by Class and Survival'):
    """
    Create fare vs survival plot
    
    Parameters:
    -----------
    df : DataFrame
        Input dataframe
    title : str
        Chart title
        
    Returns:
    --------
    Plotly figure
    """
    fig = px.box(
        df,
        x='Pclass',
        y='Fare',
        color='Survived',
        title=title,
        labels={'Pclass': 'Passenger Class', 'Fare': 'Fare ($)'},
        color_discrete_map={0: 'red', 1: 'green'}
    )
    
    fig.update_layout(height=500)
    
    return fig


def save_dataframe_summary(df, filepath):
    """
    Save a summary of the dataframe to a text file
    
    Parameters:
    -----------
    df : DataFrame
        Input dataframe
    filepath : str or Path
        Output file path
    """
    with open(filepath, 'w') as f:
        f.write("="*70 + "\n")
        f.write("  DATAFRAME SUMMARY\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Shape: {df.shape}\n\n")
        
        f.write("Columns:\n")
        f.write(str(df.columns.tolist()) + "\n\n")
        
        f.write("Data Types:\n")
        f.write(str(df.dtypes) + "\n\n")
        
        f.write("Missing Values:\n")
        f.write(str(df.isnull().sum()) + "\n\n")
        
        f.write("Descriptive Statistics:\n")
        f.write(str(df.describe()) + "\n\n")
        
        f.write("="*70 + "\n")


if __name__ == "__main__":
    print("Utility functions loaded successfully!")
    print("\nAvailable functions:")
    print("  - create_survival_rate_chart()")
    print("  - create_distribution_plot()")
    print("  - create_correlation_heatmap()")
    print("  - create_confusion_matrix_plot()")
    print("  - create_roc_curve_plot()")
    print("  - calculate_metrics()")
    print("  - print_metrics()")
    print("  - create_feature_importance_plot()")
    print("  - create_age_distribution_by_class()")
    print("  - create_fare_vs_survival_plot()")
    print("  - save_dataframe_summary()")
