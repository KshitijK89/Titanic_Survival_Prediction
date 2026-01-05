"""
Model Explainability Module
Uses SHAP and LIME for model interpretation
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

import shap
from lime import lime_tabular

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

import config


class ModelExplainer:
    """
    Explain model predictions using SHAP and LIME
    """
    
    def __init__(self, model, X_train, X_test, feature_names):
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.feature_names = feature_names
        self.explainer_shap = None
        self.explainer_lime = None
        self.shap_values = None
        
    def initialize_shap(self):
        """Initialize SHAP explainer"""
        print("Initializing SHAP explainer...")
        
        # Use appropriate explainer based on model type
        model_name = type(self.model).__name__
        
        if 'Forest' in model_name or 'Gradient' in model_name:
            self.explainer_shap = shap.TreeExplainer(self.model)
        else:
            # Use KernelExplainer for other models (slower)
            self.explainer_shap = shap.KernelExplainer(
                self.model.predict_proba, 
                shap.sample(self.X_train, 100)
            )
        
        print("SHAP explainer initialized!")
        
    def calculate_shap_values(self, X=None, max_samples=100):
        """Calculate SHAP values"""
        if self.explainer_shap is None:
            self.initialize_shap()
        
        if X is None:
            X = self.X_test
        
        # Limit samples for faster computation
        if len(X) > max_samples:
            print(f"Using {max_samples} samples for SHAP (out of {len(X)})...")
            X = X.iloc[:max_samples]
        
        print("Calculating SHAP values...")
        self.shap_values = self.explainer_shap.shap_values(X)
        
        # Handle binary classification (get positive class)
        if isinstance(self.shap_values, list):
            self.shap_values = self.shap_values[1]
        
        print("SHAP values calculated!")
        return self.shap_values
    
    def plot_shap_summary(self, max_display=15):
        """Create SHAP summary plot using Plotly"""
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # Calculate mean absolute SHAP values for each feature
        mean_shap_values = np.abs(self.shap_values).mean(axis=0)
        
        # Create dataframe for plotting
        feature_importance = pd.DataFrame({
            'Feature': self.feature_names,
            'Mean |SHAP value|': mean_shap_values
        }).sort_values('Mean |SHAP value|', ascending=True).tail(max_display)
        
        # Create plot
        fig = go.Figure(go.Bar(
            x=feature_importance['Mean |SHAP value|'],
            y=feature_importance['Feature'],
            orientation='h',
            marker=dict(
                color=feature_importance['Mean |SHAP value|'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Impact")
            )
        ))
        
        fig.update_layout(
            title='SHAP Feature Importance',
            xaxis_title='Mean |SHAP value| (average impact on model output)',
            yaxis_title='Features',
            height=max(400, max_display * 30),
            width=900
        )
        
        return fig
    
    def plot_shap_waterfall(self, instance_idx=0):
        """Create SHAP waterfall plot for a single prediction"""
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # Get SHAP values for specific instance
        instance_shap = self.shap_values[instance_idx]
        instance_values = self.X_test.iloc[instance_idx].values
        
        # Sort by absolute SHAP value
        sorted_idx = np.argsort(np.abs(instance_shap))[::-1][:15]
        
        sorted_features = [self.feature_names[i] for i in sorted_idx]
        sorted_shap_values = instance_shap[sorted_idx]
        sorted_feature_values = instance_values[sorted_idx]
        
        # Create waterfall plot
        base_value = self.explainer_shap.expected_value
        if isinstance(base_value, np.ndarray):
            base_value = base_value[1]
        
        cumsum = np.cumsum(sorted_shap_values)
        y_values = [base_value] + list(base_value + cumsum)
        
        fig = go.Figure()
        
        # Add bars
        colors = ['red' if sv < 0 else 'green' for sv in sorted_shap_values]
        
        for i, (feature, shap_val, feat_val) in enumerate(zip(sorted_features, sorted_shap_values, sorted_feature_values)):
            fig.add_trace(go.Bar(
                x=[i],
                y=[abs(shap_val)],
                name=f'{feature}={feat_val:.2f}',
                marker_color=colors[i],
                text=f'{shap_val:.3f}',
                textposition='auto',
                showlegend=True
            ))
        
        prediction = self.model.predict_proba(self.X_test.iloc[[instance_idx]])[0][1]
        
        fig.update_layout(
            title=f'SHAP Waterfall Plot - Instance {instance_idx}<br>Prediction: {prediction:.3f}',
            xaxis_title='Features',
            yaxis_title='SHAP value',
            height=600,
            width=1000,
            showlegend=True
        )
        
        return fig
    
    def plot_feature_importance_comparison(self):
        """Compare SHAP importance with model's feature importance"""
        if self.shap_values is None:
            self.calculate_shap_values()
        
        # SHAP importance
        shap_importance = np.abs(self.shap_values).mean(axis=0)
        
        # Model importance (if available)
        if hasattr(self.model, 'feature_importances_'):
            model_importance = self.model.feature_importances_
            
            # Create comparison dataframe
            importance_df = pd.DataFrame({
                'Feature': self.feature_names,
                'SHAP Importance': shap_importance / shap_importance.max(),
                'Model Importance': model_importance / model_importance.max()
            }).sort_values('SHAP Importance', ascending=True).tail(15)
            
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                y=importance_df['Feature'],
                x=importance_df['SHAP Importance'],
                name='SHAP Importance',
                orientation='h',
                marker_color='steelblue'
            ))
            
            fig.add_trace(go.Bar(
                y=importance_df['Feature'],
                x=importance_df['Model Importance'],
                name='Model Importance',
                orientation='h',
                marker_color='coral'
            ))
            
            fig.update_layout(
                title='Feature Importance Comparison',
                xaxis_title='Normalized Importance',
                yaxis_title='Features',
                height=600,
                width=1000,
                barmode='group'
            )
            
            return fig
        else:
            return self.plot_shap_summary()
    
    def initialize_lime(self):
        """Initialize LIME explainer"""
        print("Initializing LIME explainer...")
        
        self.explainer_lime = lime_tabular.LimeTabularExplainer(
            training_data=self.X_train.values,
            feature_names=self.feature_names,
            class_names=['Not Survived', 'Survived'],
            mode='classification'
        )
        
        print("LIME explainer initialized!")
    
    def explain_instance_lime(self, instance_idx=0, num_features=10):
        """Explain a single instance using LIME"""
        if self.explainer_lime is None:
            self.initialize_lime()
        
        instance = self.X_test.iloc[instance_idx].values
        
        explanation = self.explainer_lime.explain_instance(
            instance,
            self.model.predict_proba,
            num_features=num_features
        )
        
        # Extract explanation data
        exp_list = explanation.as_list()
        features = [item[0] for item in exp_list]
        values = [item[1] for item in exp_list]
        
        # Create plot
        colors = ['red' if v < 0 else 'green' for v in values]
        
        fig = go.Figure(go.Bar(
            y=features,
            x=values,
            orientation='h',
            marker_color=colors,
            text=[f'{v:.3f}' for v in values],
            textposition='auto'
        ))
        
        prediction = self.model.predict_proba(self.X_test.iloc[[instance_idx]])[0][1]
        
        fig.update_layout(
            title=f'LIME Explanation - Instance {instance_idx}<br>Predicted Probability: {prediction:.3f}',
            xaxis_title='Contribution to Prediction',
            yaxis_title='Features',
            height=max(400, num_features * 40),
            width=900
        )
        
        return fig, explanation
    
    def plot_shap_dependence(self, feature_name, interaction_feature=None):
        """Plot SHAP dependence plot"""
        if self.shap_values is None:
            self.calculate_shap_values()
        
        feature_idx = self.feature_names.index(feature_name)
        feature_values = self.X_test.iloc[:, feature_idx].values
        feature_shap = self.shap_values[:, feature_idx]
        
        if interaction_feature:
            interaction_idx = self.feature_names.index(interaction_feature)
            interaction_values = self.X_test.iloc[:, interaction_idx].values
            
            fig = go.Figure(go.Scatter(
                x=feature_values,
                y=feature_shap,
                mode='markers',
                marker=dict(
                    color=interaction_values,
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title=interaction_feature)
                ),
                text=[f'{interaction_feature}: {v:.2f}' for v in interaction_values],
                hovertemplate='%{text}<br>Value: %{x}<br>SHAP: %{y}<extra></extra>'
            ))
            
            title = f'SHAP Dependence Plot: {feature_name}<br>Colored by {interaction_feature}'
        else:
            fig = go.Figure(go.Scatter(
                x=feature_values,
                y=feature_shap,
                mode='markers',
                marker=dict(color='steelblue', size=5)
            ))
            
            title = f'SHAP Dependence Plot: {feature_name}'
        
        fig.update_layout(
            title=title,
            xaxis_title=feature_name,
            yaxis_title=f'SHAP value for {feature_name}',
            height=500,
            width=800
        )
        
        return fig
    
    def generate_explanation_report(self, output_dir=None):
        """Generate complete explanation report"""
        if output_dir is None:
            output_dir = config.REPORTS_DIR
        
        print("\nGenerating explanation report...")
        
        # SHAP summary
        fig_summary = self.plot_shap_summary()
        fig_summary.write_html(output_dir / 'shap_summary.html')
        print("✓ SHAP summary plot saved")
        
        # SHAP waterfall for first few instances
        for i in range(min(3, len(self.X_test))):
            fig_waterfall = self.plot_shap_waterfall(i)
            fig_waterfall.write_html(output_dir / f'shap_waterfall_instance_{i}.html')
        print(f"✓ SHAP waterfall plots saved for {min(3, len(self.X_test))} instances")
        
        # Feature importance comparison
        fig_comparison = self.plot_feature_importance_comparison()
        fig_comparison.write_html(output_dir / 'feature_importance_comparison.html')
        print("✓ Feature importance comparison saved")
        
        # LIME explanations
        for i in range(min(3, len(self.X_test))):
            fig_lime, _ = self.explain_instance_lime(i)
            fig_lime.write_html(output_dir / f'lime_explanation_instance_{i}.html')
        print(f"✓ LIME explanations saved for {min(3, len(self.X_test))} instances")
        
        print("\nExplanation report generated successfully!")


def explain_model():
    """
    Main function to generate model explanations
    """
    print("Loading model and data...")
    
    # Load model
    model_data = joblib.load(config.BEST_MODEL_FILE)
    model = model_data['model']
    
    # Load data (use smaller sample for faster computation)
    X_train = pd.read_csv(config.PROCESSED_DATA_DIR / 'X_train.csv')
    X_test = pd.read_csv(config.PROCESSED_DATA_DIR / 'X_test.csv')
    
    # Use subset for faster explainability
    X_train_sample = X_train.sample(min(200, len(X_train)), random_state=42)
    X_test_sample = X_test.head(100)  # Use first 100 for consistency
    
    feature_names = list(X_train.columns)
    
    print(f"Model: {model_data['model_name']}")
    print(f"Training data: {X_train_sample.shape} (sampled for speed)")
    print(f"Test data: {X_test_sample.shape} (sampled for speed)")
    print("Note: Using reduced samples for faster SHAP computation")
    
    # Initialize explainer
    explainer = ModelExplainer(model, X_train_sample, X_test_sample, feature_names)
    
    # Generate all explanations (with reduced instances)
    print("\nGenerating explanations (this may take 2-3 minutes)...")
    explainer.generate_explanation_report()
    
    return explainer


if __name__ == "__main__":
    explainer = explain_model()
    print("\n" + "="*50)
    print("Model explanation complete!")
    print("="*50)
