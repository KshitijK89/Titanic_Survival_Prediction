"""
Model Training and Evaluation Module
Trains multiple ML models, performs hyperparameter tuning, and evaluates performance
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             confusion_matrix, classification_report, roc_curve, 
                             auc, roc_auc_score)

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

import config


class TitanicModelTrainer:
    """
    Train and evaluate multiple models for Titanic survival prediction
    """
    
    def __init__(self, X_train, y_train, X_val, y_val):
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
    def train_logistic_regression(self):
        """Train Logistic Regression model"""
        print("\n" + "="*50)
        print("Training Logistic Regression...")
        print("="*50)
        
        lr = LogisticRegression(random_state=config.RANDOM_STATE, max_iter=1000)
        lr.fit(self.X_train, self.y_train)
        
        self.models['Logistic Regression'] = lr
        self._evaluate_model(lr, 'Logistic Regression')
        
    def train_random_forest(self):
        """Train Random Forest model"""
        print("\n" + "="*50)
        print("Training Random Forest...")
        print("="*50)
        
        rf = RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE)
        rf.fit(self.X_train, self.y_train)
        
        self.models['Random Forest'] = rf
        self._evaluate_model(rf, 'Random Forest')
        
    def train_gradient_boosting(self):
        """Train Gradient Boosting model"""
        print("\n" + "="*50)
        print("Training Gradient Boosting...")
        print("="*50)
        
        gb = GradientBoostingClassifier(n_estimators=100, random_state=config.RANDOM_STATE)
        gb.fit(self.X_train, self.y_train)
        
        self.models['Gradient Boosting'] = gb
        self._evaluate_model(gb, 'Gradient Boosting')
        
    def train_svm(self):
        """Train Support Vector Machine model"""
        print("\n" + "="*50)
        print("Training SVM...")
        print("="*50)
        
        svm = SVC(kernel='rbf', probability=True, random_state=config.RANDOM_STATE)
        svm.fit(self.X_train, self.y_train)
        
        self.models['SVM'] = svm
        self._evaluate_model(svm, 'SVM')
        
    def _evaluate_model(self, model, model_name):
        """Evaluate a single model"""
        # Predictions
        y_pred = model.predict(self.X_val)
        y_pred_proba = model.predict_proba(self.X_val)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Metrics
        accuracy = accuracy_score(self.y_val, y_pred)
        precision = precision_score(self.y_val, y_pred)
        recall = recall_score(self.y_val, y_pred)
        f1 = f1_score(self.y_val, y_pred)
        
        # Store results
        self.results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'confusion_matrix': confusion_matrix(self.y_val, y_pred)
        }
        
        # Print results
        print(f"\n{model_name} Results:")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        
    def train_all_models(self):
        """Train all models"""
        self.train_logistic_regression()
        self.train_random_forest()
        self.train_gradient_boosting()
        self.train_svm()
        
        print("\n" + "="*50)
        print("All models trained successfully!")
        print("="*50)
        
    def hyperparameter_tuning(self, model_name='Random Forest'):
        """Perform hyperparameter tuning for a specific model"""
        print(f"\n{'='*50}")
        print(f"Hyperparameter Tuning for {model_name}...")
        print("="*50)
        
        if model_name == 'Random Forest':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
            model = RandomForestClassifier(random_state=config.RANDOM_STATE)
            
        elif model_name == 'Logistic Regression':
            param_grid = {
                'C': [0.01, 0.1, 1, 10, 100],
                'penalty': ['l2'],
                'solver': ['lbfgs']
            }
            model = LogisticRegression(random_state=config.RANDOM_STATE, max_iter=1000)
            
        elif model_name == 'Gradient Boosting':
            param_grid = {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
            model = GradientBoostingClassifier(random_state=config.RANDOM_STATE)
            
        elif model_name == 'SVM':
            param_grid = {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            }
            model = SVC(probability=True, random_state=config.RANDOM_STATE)
        
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            model, 
            param_grid, 
            cv=config.CV_FOLDS, 
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(self.X_train, self.y_train)
        
        print(f"\nBest parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
        # Update model with best estimator
        self.models[f'{model_name} (Tuned)'] = grid_search.best_estimator_
        self._evaluate_model(grid_search.best_estimator_, f'{model_name} (Tuned)')
        
        return grid_search.best_estimator_, grid_search.best_params_
        
    def cross_validate_all(self):
        """Perform cross-validation on all models"""
        print("\n" + "="*50)
        print("Cross-Validation Results")
        print("="*50)
        
        cv_results = {}
        
        for name, model in self.models.items():
            scores = cross_val_score(
                model, 
                self.X_train, 
                self.y_train, 
                cv=config.CV_FOLDS, 
                scoring='accuracy'
            )
            cv_results[name] = {
                'scores': scores,
                'mean': scores.mean(),
                'std': scores.std()
            }
            print(f"\n{name}:")
            print(f"  CV Scores: {scores}")
            print(f"  Mean: {scores.mean():.4f} (+/- {scores.std():.4f})")
        
        return cv_results
        
    def select_best_model(self):
        """Select the best model based on validation performance"""
        best_f1 = 0
        best_name = None
        
        for name, results in self.results.items():
            if results['f1_score'] > best_f1:
                best_f1 = results['f1_score']
                best_name = name
        
        self.best_model_name = best_name
        self.best_model = self.models[best_name]
        
        print(f"\n{'='*50}")
        print(f"Best Model: {best_name}")
        print(f"F1-Score: {best_f1:.4f}")
        print("="*50)
        
        return self.best_model, best_name
        
    def save_best_model(self, filepath=None):
        """Save the best model"""
        if filepath is None:
            filepath = config.BEST_MODEL_FILE
        
        if self.best_model is None:
            self.select_best_model()
        
        model_data = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'results': self.results[self.best_model_name]
        }
        
        joblib.dump(model_data, filepath)
        print(f"\nBest model saved to {filepath}")
        
    def plot_model_comparison(self):
        """Create a comparison plot of all models"""
        # Prepare data
        models = list(self.results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Accuracy', 'Precision', 'Recall', 'F1-Score']
        )
        
        colors = px.colors.qualitative.Plotly
        
        for idx, metric in enumerate(metrics):
            row = idx // 2 + 1
            col = idx % 2 + 1
            
            values = [self.results[model][metric] for model in models]
            
            fig.add_trace(
                go.Bar(
                    x=models,
                    y=values,
                    name=metric.capitalize(),
                    marker_color=colors[idx],
                    text=[f'{v:.3f}' for v in values],
                    textposition='auto',
                    showlegend=False
                ),
                row=row, col=col
            )
        
        fig.update_layout(
            title_text="Model Performance Comparison",
            height=700,
            showlegend=False
        )
        
        fig.update_xaxes(tickangle=-45)
        
        return fig
    
    def plot_confusion_matrices(self):
        """Plot confusion matrices for all models"""
        n_models = len(self.models)
        
        fig = make_subplots(
            rows=(n_models + 1) // 2, 
            cols=2,
            subplot_titles=list(self.results.keys()),
            specs=[[{'type': 'heatmap'}, {'type': 'heatmap'}]] * ((n_models + 1) // 2)
        )
        
        for idx, (name, results) in enumerate(self.results.items()):
            row = idx // 2 + 1
            col = idx % 2 + 1
            
            cm = results['confusion_matrix']
            
            fig.add_trace(
                go.Heatmap(
                    z=cm,
                    x=['Predicted 0', 'Predicted 1'],
                    y=['Actual 0', 'Actual 1'],
                    colorscale='Blues',
                    showscale=True,
                    text=cm,
                    texttemplate='%{text}',
                    textfont={"size": 16}
                ),
                row=row, col=col
            )
        
        fig.update_layout(
            title_text="Confusion Matrices",
            height=400 * ((n_models + 1) // 2),
        )
        
        return fig
    
    def plot_roc_curves(self):
        """Plot ROC curves for all models"""
        fig = go.Figure()
        
        for name, results in self.results.items():
            if results['probabilities'] is not None:
                fpr, tpr, _ = roc_curve(self.y_val, results['probabilities'])
                auc_score = auc(fpr, tpr)
                
                fig.add_trace(go.Scatter(
                    x=fpr, y=tpr,
                    name=f'{name} (AUC={auc_score:.3f})',
                    mode='lines'
                ))
        
        # Add diagonal line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            name='Random Classifier',
            mode='lines',
            line=dict(dash='dash', color='gray')
        ))
        
        fig.update_layout(
            title='ROC Curves Comparison',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            width=800,
            height=600
        )
        
        return fig


def train_and_evaluate_models():
    """
    Main function to load data, train models, and save results
    """
    print("Loading preprocessed data...")
    
    # Load processed data
    X = pd.read_csv(config.PROCESSED_DATA_DIR / 'X_train.csv')
    y = pd.read_csv(config.PROCESSED_DATA_DIR / 'y_train.csv')['Survived'].values
    
    # Split into train and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    
    print(f"Training set size: {X_train.shape}")
    print(f"Validation set size: {X_val.shape}")
    
    # Initialize trainer
    trainer = TitanicModelTrainer(X_train, y_train, X_val, y_val)
    
    # Train all models
    trainer.train_all_models()
    
    # Hyperparameter tuning for best model
    trainer.hyperparameter_tuning('Random Forest')
    
    # Cross-validation
    cv_results = trainer.cross_validate_all()
    
    # Select and save best model
    trainer.select_best_model()
    trainer.save_best_model()
    
    # Generate plots
    print("\nGenerating comparison plots...")
    fig_comparison = trainer.plot_model_comparison()
    fig_comparison.write_html(config.REPORTS_DIR / 'model_comparison.html')
    
    fig_cm = trainer.plot_confusion_matrices()
    fig_cm.write_html(config.REPORTS_DIR / 'confusion_matrices.html')
    
    fig_roc = trainer.plot_roc_curves()
    fig_roc.write_html(config.REPORTS_DIR / 'roc_curves.html')
    
    print("\nPlots saved to reports directory!")
    
    return trainer


if __name__ == "__main__":
    trainer = train_and_evaluate_models()
    print("\n" + "="*50)
    print("Model training and evaluation complete!")
    print("="*50)
