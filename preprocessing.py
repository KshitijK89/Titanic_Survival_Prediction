"""
Data Preprocessing and Feature Engineering Module
Handles data cleaning, transformation, and feature creation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import re
import config


class TitanicDataProcessor:
    """
    A comprehensive data processor for Titanic dataset
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.age_medians = {}
        self.fare_medians = {}
        
    def extract_title(self, name):
        """Extract title from passenger name"""
        title_search = re.search(r' ([A-Za-z]+)\.', name)
        if title_search:
            return title_search.group(1)
        return ''
    
    def clean_titles(self, title):
        """Consolidate rare titles into common categories"""
        if title in ['Lady', 'Countess', 'Capt', 'Col', 'Don', 'Dr', 'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona']:
            return 'Rare'
        elif title in ['Mlle', 'Ms']:
            return 'Miss'
        elif title == 'Mme':
            return 'Mrs'
        else:
            return title
    
    def handle_missing_values(self, df, is_train=True):
        """
        Handle missing values in the dataset
        
        Parameters:
        -----------
        df : DataFrame
            Input dataframe
        is_train : bool
            Whether this is training data (affects Age imputation strategy)
            
        Returns:
        --------
        DataFrame with missing values handled
        """
        df = df.copy()
        
        # Age: Fill with median by Pclass and Sex
        if df['Age'].isnull().sum() > 0:
            if is_train:
                self.age_medians = df.groupby(['Pclass', 'Sex'])['Age'].median().to_dict()
            
            for (pclass, sex), median_age in self.age_medians.items():
                mask = (df['Pclass'] == pclass) & (df['Sex'] == sex) & (df['Age'].isnull())
                df.loc[mask, 'Age'] = median_age
            
            # Fill remaining nulls with overall median
            if df['Age'].isnull().sum() > 0:
                df['Age'].fillna(df['Age'].median(), inplace=True)
        
        # Embarked: Fill with mode
        if df['Embarked'].isnull().sum() > 0:
            df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
        
        # Fare: Fill with median by Pclass
        if df['Fare'].isnull().sum() > 0:
            if is_train:
                self.fare_medians = df.groupby('Pclass')['Fare'].median().to_dict()
            
            for pclass, median_fare in self.fare_medians.items():
                mask = (df['Pclass'] == pclass) & (df['Fare'].isnull())
                df.loc[mask, 'Fare'] = median_fare
            
            # Fill remaining nulls with overall median
            if df['Fare'].isnull().sum() > 0:
                df['Fare'].fillna(df['Fare'].median(), inplace=True)
        
        # Cabin: Fill with 'Unknown'
        if 'Cabin' in df.columns:
            df['Cabin'] = df['Cabin'].fillna('Unknown')
        
        return df
    
    def engineer_features(self, df):
        """
        Create new features from existing ones
        
        Parameters:
        -----------
        df : DataFrame
            Input dataframe
            
        Returns:
        --------
        DataFrame with engineered features
        """
        df = df.copy()
        
        # Extract Title from Name
        df['Title'] = df['Name'].apply(self.extract_title)
        df['Title'] = df['Title'].apply(self.clean_titles)
        
        # Family Size
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        
        # Is Alone
        df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
        
        # Age Groups
        df['AgeGroup'] = pd.cut(df['Age'], bins=config.AGE_BINS, 
                                labels=config.AGE_LABELS, include_lowest=True)
        
        # Fare Groups
        df['FareGroup'] = pd.cut(df['Fare'], bins=config.FARE_BINS, 
                                 labels=config.FARE_LABELS, include_lowest=True)
        
        # Cabin Deck (first letter of cabin)
        if 'Cabin' in df.columns:
            df['Deck'] = df['Cabin'].apply(lambda x: x[0] if x != 'Unknown' else 'U')
        
        # Ticket Prefix
        df['TicketPrefix'] = df['Ticket'].apply(lambda x: x.split()[0] if ' ' in str(x) else 'None')
        
        # Age * Class interaction
        df['Age_Class'] = df['Age'] * df['Pclass']
        
        # Fare per person
        df['Fare_Per_Person'] = df['Fare'] / df['FamilySize']
        
        return df
    
    def encode_categorical_features(self, df, is_train=True):
        """
        Encode categorical features
        
        Parameters:
        -----------
        df : DataFrame
            Input dataframe
        is_train : bool
            Whether this is training data
            
        Returns:
        --------
        DataFrame with encoded features
        """
        df = df.copy()
        
        # Binary encoding for Sex
        df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
        
        # Label encoding for Title
        if is_train:
            self.label_encoders['Title'] = LabelEncoder()
            df['Title'] = self.label_encoders['Title'].fit_transform(df['Title'])
        else:
            # Handle unseen titles
            title_classes = self.label_encoders['Title'].classes_
            df['Title'] = df['Title'].apply(
                lambda x: x if x in title_classes else title_classes[0]
            )
            df['Title'] = self.label_encoders['Title'].transform(df['Title'])
        
        # One-hot encoding for Embarked - ensure all categories are present
        embarked_dummies = pd.get_dummies(df['Embarked'], prefix='Embarked', drop_first=True)
        
        # Ensure both Embarked_Q and Embarked_S exist
        if 'Embarked_Q' not in embarked_dummies.columns:
            embarked_dummies['Embarked_Q'] = 0
        if 'Embarked_S' not in embarked_dummies.columns:
            embarked_dummies['Embarked_S'] = 0
            
        df = pd.concat([df, embarked_dummies], axis=1)
        
        # One-hot encoding for AgeGroup - ensure all categories are present
        agegroup_dummies = pd.get_dummies(df['AgeGroup'], prefix='AgeGroup', drop_first=True)
        
        # Ensure all age group categories exist
        expected_age_groups = ['AgeGroup_Teen', 'AgeGroup_Adult', 'AgeGroup_Middle_Aged', 'AgeGroup_Senior']
        for col in expected_age_groups:
            if col not in agegroup_dummies.columns:
                agegroup_dummies[col] = 0
                
        df = pd.concat([df, agegroup_dummies], axis=1)
        
        # One-hot encoding for FareGroup - ensure all categories are present
        faregroup_dummies = pd.get_dummies(df['FareGroup'], prefix='FareGroup', drop_first=True)
        
        # Ensure all fare group categories exist
        expected_fare_groups = ['FareGroup_Medium', 'FareGroup_High', 'FareGroup_Very_High']
        for col in expected_fare_groups:
            if col not in faregroup_dummies.columns:
                faregroup_dummies[col] = 0
                
        df = pd.concat([df, faregroup_dummies], axis=1)
        
        return df
    
    def select_features(self, df):
        """
        Select relevant features for modeling
        
        Parameters:
        -----------
        df : DataFrame
            Input dataframe
            
        Returns:
        --------
        DataFrame with selected features
        """
        # Features to keep
        feature_cols = [
            'Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare',
            'FamilySize', 'IsAlone', 'Title', 'Age_Class', 'Fare_Per_Person'
        ]
        
        # Add one-hot encoded columns
        embarked_cols = [col for col in df.columns if col.startswith('Embarked_')]
        agegroup_cols = [col for col in df.columns if col.startswith('AgeGroup_')]
        faregroup_cols = [col for col in df.columns if col.startswith('FareGroup_')]
        
        feature_cols.extend(embarked_cols)
        feature_cols.extend(agegroup_cols)
        feature_cols.extend(faregroup_cols)
        
        # Filter to existing columns
        feature_cols = [col for col in feature_cols if col in df.columns]
        
        return df[feature_cols]
    
    def scale_features(self, df, is_train=True):
        """
        Scale numerical features
        
        Parameters:
        -----------
        df : DataFrame
            Input dataframe
        is_train : bool
            Whether this is training data
            
        Returns:
        --------
        DataFrame with scaled features
        """
        df = df.copy()
        
        # Features to scale
        scale_cols = ['Age', 'Fare', 'FamilySize', 'Age_Class', 'Fare_Per_Person']
        scale_cols = [col for col in scale_cols if col in df.columns]
        
        if is_train:
            df[scale_cols] = self.scaler.fit_transform(df[scale_cols])
        else:
            df[scale_cols] = self.scaler.transform(df[scale_cols])
        
        return df
    
    def process(self, df, is_train=True):
        """
        Complete preprocessing pipeline
        
        Parameters:
        -----------
        df : DataFrame
            Input dataframe
        is_train : bool
            Whether this is training data
            
        Returns:
        --------
        Processed DataFrame ready for modeling
        """
        print(f"Starting preprocessing... Shape: {df.shape}")
        
        # Handle missing values
        df = self.handle_missing_values(df, is_train)
        print(f"After handling missing values: {df.shape}")
        
        # Engineer features
        df = self.engineer_features(df)
        print(f"After feature engineering: {df.shape}")
        
        # Encode categorical features
        df = self.encode_categorical_features(df, is_train)
        print(f"After encoding: {df.shape}")
        
        # Select features
        df = self.select_features(df)
        print(f"After feature selection: {df.shape}")
        
        # Scale features
        df = self.scale_features(df, is_train)
        print(f"After scaling: {df.shape}")
        
        if is_train:
            self.feature_names = df.columns.tolist()
        
        print("Preprocessing complete!")
        return df
    
    def save(self, filepath=None):
        """Save the processor"""
        if filepath is None:
            filepath = config.SCALER_FILE
        
        joblib.dump({
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'age_medians': self.age_medians if hasattr(self, 'age_medians') else None,
            'fare_medians': self.fare_medians if hasattr(self, 'fare_medians') else None,
            'feature_names': self.feature_names
        }, filepath)
        print(f"Processor saved to {filepath}")
    
    def load(self, filepath=None):
        """Load the processor"""
        if filepath is None:
            filepath = config.SCALER_FILE
        
        data = joblib.load(filepath)
        self.scaler = data['scaler']
        self.label_encoders = data['label_encoders']
        self.age_medians = data['age_medians']
        self.fare_medians = data['fare_medians']
        self.feature_names = data['feature_names']
        print(f"Processor loaded from {filepath}")


def load_and_preprocess_data():
    """
    Load and preprocess the Titanic dataset
    
    Returns:
    --------
    tuple: (X_train, y_train, X_test, test_ids, processor, train_df, test_df)
    """
    # Load data
    print("Loading data...")
    train_df = pd.read_csv(config.TRAIN_FILE)
    test_df = pd.read_csv(config.TEST_FILE)
    
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")
    
    # Store target and IDs
    y_train = train_df['Survived'].values
    train_ids = train_df['PassengerId'].values
    test_ids = test_df['PassengerId'].values
    
    # Initialize processor
    processor = TitanicDataProcessor()
    
    # Process training data
    print("\nProcessing training data...")
    X_train = processor.process(train_df.drop('Survived', axis=1), is_train=True)
    
    # Process test data
    print("\nProcessing test data...")
    X_test = processor.process(test_df, is_train=False)
    
    # Ensure same features
    missing_cols = set(X_train.columns) - set(X_test.columns)
    for col in missing_cols:
        X_test[col] = 0
    
    X_test = X_test[X_train.columns]
    
    # Save processor
    processor.save()
    
    # Save processed data
    X_train.to_csv(config.PROCESSED_DATA_DIR / 'X_train.csv', index=False)
    X_test.to_csv(config.PROCESSED_DATA_DIR / 'X_test.csv', index=False)
    pd.DataFrame({'Survived': y_train}).to_csv(config.PROCESSED_DATA_DIR / 'y_train.csv', index=False)
    pd.DataFrame({'PassengerId': test_ids}).to_csv(config.PROCESSED_DATA_DIR / 'test_ids.csv', index=False)
    
    print("\nPreprocessed data saved!")
    
    return X_train, y_train, X_test, test_ids, processor, train_df, test_df


if __name__ == "__main__":
    X_train, y_train, X_test, test_ids, processor, train_df, test_df = load_and_preprocess_data()
    print("\nPreprocessing complete!")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"Features: {list(X_train.columns)}")
