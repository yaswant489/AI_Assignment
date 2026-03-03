"""
POKEMON LEGENDARY PREDICTION SYSTEM
Predict whether a Pokemon is Legendary based on its stats
Author: [Your Name]
Student ID: [Your ID]
Course: [Your Course]
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                            roc_auc_score, roc_curve, confusion_matrix, classification_report)
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# SECTION 1: CONFIGURATION - CHANGE THIS PATH!
# ============================================================================

# !!! CHANGE THIS PATH TO WHERE YOU SAVED THE FILE !!!
DATASET_PATH = r'C:\Users\Admin\Downloads\Pokimon\Pokemon.csv' 
# Examples:
# Windows: r'C:\Users\YourName\Downloads\Pokemon.csv'
# Mac: '/Users/YourName/Downloads/Pokemon.csv'
# Linux: '/home/YourName/Downloads/Pokemon.csv'
# Same folder: 'Pokemon.csv'

# ============================================================================
# SECTION 2: UTILITY FUNCTIONS
# ============================================================================

def setup_directories():
    """Create necessary directories for saving outputs"""
    directories = ['models', 'plots', 'data']
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"Created directory: {directory}")

def load_pokemon_data():
    """
    Load the Pokemon dataset from the hardcoded path
    """
    try:
        df = pd.read_csv(DATASET_PATH)
        print("="*60)
        print("POKEMON DATASET LOADED SUCCESSFULLY")
        print("="*60)
        print(f"Dataset Shape: {df.shape[0]} Pokemon, {df.shape[1]} features")
        print(f"\nFeatures: {', '.join(df.columns)}")
        
        # Display class distribution
        legendary_count = df['Legendary'].sum()
        print(f"\nClass Distribution:")
        print(f"   Non-Legendary: {len(df) - legendary_count} Pokemon ({(len(df)-legendary_count)/len(df)*100:.1f}%)")
        print(f"   Legendary: {legendary_count} Pokemon ({legendary_count/len(df)*100:.1f}%)")
        
        return df
    except FileNotFoundError:
        print("\n" + "="*60)
        print("ERROR: Dataset not found!")
        print("="*60)
        print(f"\nTried to load from: {DATASET_PATH}")
        print("\nPlease check:")
        print("1. The file exists at that location")
        print("2. The file name is exactly 'Pokemon.csv'")
        print("3. You have permission to read the file")
        print("\nOr change the DATASET_PATH variable in the code")
        return None

# ============================================================================
# SECTION 3: DATA PREPROCESSING CLASS
# ============================================================================

class PokemonDataPreprocessor:
    """Class for preprocessing Pokemon dataset"""
    
    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.categorical_features = ['Type 1', 'Type 2', 'Generation']
        self.numeric_features = ['Total', 'HP', 'Attack', 'Defense', 'Sp. Atk', 'Sp. Def', 'Speed']
        
    def explore_data(self, df: pd.DataFrame):
        """Perform comprehensive data exploration"""
        print("\n" + "="*60)
        print("POKEMON DATA EXPLORATION")
        print("="*60)
        
        # Basic info
        print(f"\nFirst 5 Pokemon:")
        print(df[['Name', 'Type 1', 'Type 2', 'Total', 'Legendary']].head())
        
        # Check for missing values
        print("\nMissing Values:")
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if len(missing) == 0:
            print("   No missing values found! Dataset is clean.")
        else:
            for col, val in missing.items():
                print(f"   {col}: {val} missing values")
        
        # Data types
        print("\nData Types:")
        for col, dtype in df.dtypes.items():
            print(f"   {col}: {dtype}")
        
        # Basic statistics for numeric features
        print("\nStatistics for Battle Stats:")
        print(df[['Total', 'HP', 'Attack', 'Defense', 'Sp. Atk', 'Sp. Def', 'Speed']].describe())
        
        # Type distribution
        print("\nMost Common Pokemon Types (Type 1):")
        type_counts = df['Type 1'].value_counts().head(10)
        for type_name, count in type_counts.items():
            print(f"   {type_name}: {count} Pokemon")
        
        # Generation distribution
        print("\nPokemon by Generation:")
        gen_counts = df['Generation'].value_counts().sort_index()
        for gen, count in gen_counts.items():
            print(f"   Generation {gen}: {count} Pokemon")
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values (especially Type 2)"""
        print("\n" + "="*60)
        print("HANDLING MISSING VALUES")
        print("="*60)
        
        df_clean = df.copy()
        
        # Fill missing Type 2 with 'None'
        if 'Type 2' in df_clean.columns:
            missing_count = df_clean['Type 2'].isnull().sum()
            df_clean['Type 2'] = df_clean['Type 2'].fillna('None')
            print(f"Filled {missing_count} missing Type 2 values with 'None'")
        
        return df_clean
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create new features from existing ones"""
        print("\n" + "="*60)
        print("FEATURE ENGINEERING")
        print("="*60)
        
        df_feat = df.copy()
        
        # Create offensive/defensive balance features
        df_feat['Offensive_Total'] = df_feat['Attack'] + df_feat['Sp. Atk']
        df_feat['Defensive_Total'] = df_feat['Defense'] + df_feat['Sp. Def']
        df_feat['Attack_Defense_Ratio'] = df_feat['Attack'] / (df_feat['Defense'] + 1)
        df_feat['Speed_Total_Ratio'] = df_feat['Speed'] / (df_feat['Total'] + 1)
        
        print("Created new features:")
        print("   - Offensive_Total (Attack + Sp. Atk)")
        print("   - Defensive_Total (Defense + Sp. Def)")
        print("   - Attack_Defense_Ratio")
        print("   - Speed_Total_Ratio")
        
        return df_feat
    
    def encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical features"""
        print("\n" + "="*60)
        print("ENCODING CATEGORICAL FEATURES")
        print("="*60)
        
        df_encoded = df.copy()
        
        for col in self.categorical_features:
            if col in df_encoded.columns:
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                self.label_encoders[col] = le
                print(f"Encoded {col}: {len(le.classes_)} unique values")
        
        return df_encoded
    
    def prepare_features(self, df: pd.DataFrame) -> tuple:
        """Prepare features and target for modeling"""
        print("\n" + "="*60)
        print("FEATURE PREPARATION")
        print("="*60)
        
        # Define all features to use
        feature_cols = (self.numeric_features + 
                       ['Type 1', 'Type 2', 'Generation'] +
                       ['Offensive_Total', 'Defensive_Total', 
                        'Attack_Defense_Ratio', 'Speed_Total_Ratio'])
        
        # Keep only columns that exist
        available_features = [col for col in feature_cols if col in df.columns]
        
        X = df[available_features].copy()
        y = df['Legendary'].copy()
        
        self.feature_names = X.columns.tolist()
        
        print(f"\nFeatures used ({len(self.feature_names)}):")
        for feat in self.feature_names:
            print(f"   - {feat}")
        
        return X, y
    
    def split_and_scale(self, X: pd.DataFrame, y: pd.Series) -> tuple:
        """Split data and scale features"""
        # Split the data (stratify to maintain class balance)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        
        print(f"\nData Split:")
        print(f"   Training set: {len(X_train)} Pokemon ({len(X_train)/len(X)*100:.1f}%)")
        print(f"   Testing set: {len(X_test)} Pokemon ({len(X_test)/len(X)*100:.1f}%)")
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"\nFeature Scaling: StandardScaler applied")
        
        return X_train_scaled, X_test_scaled, y_train, y_test

# ============================================================================
# SECTION 4: MODEL CLASSES
# ============================================================================

class BaseModel:
    """Base class for all models"""
    
    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.is_trained = False
        
    def train(self, X_train, y_train):
        """Train the model"""
        print(f"   Training {self.name}...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
    def predict(self, X):
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict_proba(X)

class LogisticRegressionModel(BaseModel):
    """Logistic Regression Classifier"""
    
    def __init__(self):
        super().__init__("Logistic Regression")
        self.model = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')

class RandomForestModel(BaseModel):
    """Random Forest Classifier"""
    
    def __init__(self):
        super().__init__("Random Forest")
        self.model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')

class KNNModel(BaseModel):
    """K-Nearest Neighbors Classifier"""
    
    def __init__(self, n_neighbors=5):
        super().__init__("K-Nearest Neighbors")
        self.model = KNeighborsClassifier(n_neighbors=n_neighbors)

# ============================================================================
# SECTION 5: MODEL TRAINER AND EVALUATOR
# ============================================================================

class ModelTrainer:
    """Class to handle model training and comparison"""
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
    def add_model(self, name: str, model: BaseModel):
        """Add a model to the trainer"""
        self.models[name] = model
        
    def train_all(self, X_train, y_train):
        """Train all added models"""
        print("\n" + "="*60)
        print("MODEL TRAINING")
        print("="*60)
        
        for name, model in self.models.items():
            model.train(X_train, y_train)
            print(f"{name} trained successfully")
            
    def evaluate_all(self, X_test, y_test):
        """Evaluate all trained models"""
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        for name, model in self.models.items():
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            
            self.results[name] = {
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'ROC-AUC': roc_auc,
                'Predictions': y_pred,
                'Probabilities': y_pred_proba
            }
            
            print(f"\n{name} Results:")
            print(f"   Accuracy:  {accuracy:.4f}")
            print(f"   Precision: {precision:.4f}")
            print(f"   Recall:    {recall:.4f}")
            print(f"   F1-Score:  {f1:.4f}")
            print(f"   ROC-AUC:   {roc_auc:.4f}")
    
    def get_best_model(self, metric: str = 'F1-Score'):
        """Get the best model based on specified metric"""
        if not self.results:
            raise ValueError("No evaluation results available")
        
        best_name = max(self.results, key=lambda x: self.results[x][metric])
        best_value = self.results[best_name][metric]
        
        self.best_model_name = best_name
        self.best_model = self.models[best_name]
        
        return best_name, best_value
    
    def cross_validation(self, X, y, cv_folds: int = 5):
        """Perform cross-validation for all models"""
        print("\n" + "="*60)
        print(f"CROSS-VALIDATION ({cv_folds}-FOLD)")
        print("="*60)
        
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        for name, model in self.models.items():
            cv_scores = cross_val_score(model.model, X, y, cv=cv, scoring='f1')
            print(f"\n{name} Cross-Validation:")
            print(f"   Fold scores: {[f'{score:.4f}' for score in cv_scores]}")
            print(f"   Mean F1: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores)*2:.4f})")

# ============================================================================
# SECTION 6: VISUALIZATION FUNCTIONS
# ============================================================================

def plot_confusion_matrices(y_test, results, save_path: str = 'plots/confusion_matrices.png'):
    """Plot confusion matrices for all models"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for idx, (name, result) in enumerate(results.items()):
        cm = confusion_matrix(y_test, result['Predictions'])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd', ax=axes[idx],
                   xticklabels=['Non-Legendary', 'Legendary'],
                   yticklabels=['Non-Legendary', 'Legendary'])
        axes[idx].set_title(f'{name} - Confusion Matrix', fontsize=12)
        axes[idx].set_xlabel('Predicted', fontsize=10)
        axes[idx].set_ylabel('Actual', fontsize=10)
        
        # Add metrics as text
        axes[idx].text(0.5, -0.15, 
                      f"Accuracy: {result['Accuracy']:.3f} | F1: {result['F1-Score']:.3f}",
                      transform=axes[idx].transAxes, ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrices saved to {save_path}")

def plot_roc_curves(y_test, results, save_path: str = 'plots/roc_curves.png'):
    """Plot ROC curves for all models"""
    plt.figure(figsize=(8, 6))
    
    colors = ['blue', 'green', 'orange']
    for idx, (name, result) in enumerate(results.items()):
        fpr, tpr, _ = roc_curve(y_test, result['Probabilities'])
        plt.plot(fpr, tpr, color=colors[idx], lw=2, 
                label=f"{name} (AUC = {result['ROC-AUC']:.3f})")
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Pokemon Legendary Prediction', fontsize=14)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"ROC curves saved to {save_path}")

def plot_feature_importance(model, feature_names, save_path: str = 'plots/feature_importance.png'):
    """Plot feature importance from Random Forest"""
    if hasattr(model.model, 'feature_importances_'):
        importance = model.model.feature_importances_
        
        # Sort features by importance
        indices = np.argsort(importance)[::-1][:15]  # Top 15
        
        plt.figure(figsize=(10, 6))
        
        bars = plt.bar(range(len(indices)), importance[indices], alpha=0.7, color='coral')
        plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45, ha='right')
        plt.xlabel('Features', fontsize=12)
        plt.ylabel('Importance Score', fontsize=12)
        plt.title('Feature Importance - Random Forest', fontsize=14)
        
        # Add value labels
        for bar, idx in zip(bars, indices):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{importance[idx]:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Feature importance plot saved to {save_path}")
    else:
        print("Model does not support feature importance")

def plot_model_comparison(results, save_path: str = 'plots/model_comparison.png'):
    """Plot model comparison bar chart"""
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(metrics))
    width = 0.25
    
    colors = ['#2E86AB', '#A23B72', '#F18F01']
    for i, (name, result) in enumerate(results.items()):
        values = [result[m] for m in metrics]
        offset = width * (i - 1)  # Center the bars
        bars = ax.bar(x + offset, values, width, label=name, color=colors[i], alpha=0.8)
        
        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel('Metrics', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison - Pokemon Legendary Prediction', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Model comparison plot saved to {save_path}")

def plot_type_distribution(df, save_path: str = 'plots/type_distribution.png'):
    """Plot distribution of Pokemon types"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Type 1 distribution
    type1_counts = df['Type 1'].value_counts().head(10)
    axes[0].barh(range(len(type1_counts)), type1_counts.values, color='coral')
    axes[0].set_yticks(range(len(type1_counts)))
    axes[0].set_yticklabels(type1_counts.index)
    axes[0].set_xlabel('Count')
    axes[0].set_title('Top 10 Primary Types')
    
    # Legendary vs Non-Legendary stats - FIXED VERSION
    legendary_stats = df.groupby('Legendary')[['Total', 'HP', 'Attack', 'Defense', 'Sp. Atk', 'Sp. Def', 'Speed']].mean()
    
    # Check if both classes exist
    if 0 in legendary_stats.index and 1 in legendary_stats.index:
        non_legendary_stats = legendary_stats.loc[0].values
        legendary_stats_values = legendary_stats.loc[1].values
    else:
        # Handle case where one class might be missing
        non_legendary_stats = legendary_stats.loc[0].values if 0 in legendary_stats.index else np.zeros(len(legendary_stats.columns))
        legendary_stats_values = legendary_stats.loc[1].values if 1 in legendary_stats.index else np.zeros(len(legendary_stats.columns))
    
    x = np.arange(len(legendary_stats.columns))
    width = 0.35
    
    axes[1].bar(x - width/2, non_legendary_stats, width, label='Non-Legendary', color='skyblue')
    axes[1].bar(x + width/2, legendary_stats_values, width, label='Legendary', color='gold')
    axes[1].set_xlabel('Stats')
    axes[1].set_ylabel('Average Value')
    axes[1].set_title('Average Stats: Legendary vs Non-Legendary')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(legendary_stats.columns, rotation=45)
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Type distribution plot saved to {save_path}")

# ============================================================================
# SECTION 7: INTERACTIVE PREDICTION MODE
# ============================================================================

def interactive_prediction(preprocessor, trainer, original_df):
    """Interactive CLI for making predictions"""
    print("\n" + "="*60)
    print("INTERACTIVE PREDICTION MODE - POKEMON LEGENDARY CHECKER")
    print("="*60)
    
    print(f"\nUsing model: {trainer.best_model_name}")
    print("\nEnter Pokemon stats to predict if it's Legendary:")
    print("   (Type 'quit' to exit, 'example' to see sample Pokemon)\n")
    
    # Show some example Pokemon
    print("Sample Pokemon for reference:")
    sample = original_df[['Name', 'Type 1', 'Total', 'Attack', 'Defense', 'Sp. Atk', 'Sp. Def', 'Speed', 'Legendary']].sample(5)
    for _, row in sample.iterrows():
        legend = "LEGENDARY" if row['Legendary'] else "Normal"
        print(f"   {row['Name']}: {row['Type 1']}, Total={row['Total']}, Attack={row['Attack']}, "
              f"Defense={row['Defense']}, Speed={row['Speed']} - {legend}")
    
    while True:
        print("\n" + "-"*60)
        
        try:
            # Get user input
            name = input("Enter Pokemon name (optional): ").strip()
            if name.lower() == 'quit':
                break
            if name.lower() == 'example':
                continue
            
            total = float(input("Enter Total stats [e.g., 600]: ").strip())
            hp = float(input("Enter HP [e.g., 80]: ").strip())
            attack = float(input("Enter Attack [e.g., 100]: ").strip())
            defense = float(input("Enter Defense [e.g., 90]: ").strip())
            sp_atk = float(input("Enter Special Attack [e.g., 100]: ").strip())
            sp_def = float(input("Enter Special Defense [e.g., 90]: ").strip())
            speed = float(input("Enter Speed [e.g., 95]: ").strip())
            
            type1 = input("Enter Type 1 [e.g., Fire, Water, Grass]: ").strip()
            type2 = input("Enter Type 2 (or 'None' if none): ").strip()
            if type2.lower() in ['none', '']:
                type2 = 'None'
            
            generation = int(input("Enter Generation (1-6): ").strip())
            
            # Create engineered features
            offensive_total = attack + sp_atk
            defensive_total = defense + sp_def
            attack_defense_ratio = attack / (defense + 1)
            speed_total_ratio = speed / (total + 1)
            
            # Create DataFrame with same columns as training
            input_data = pd.DataFrame({
                'Total': [total],
                'HP': [hp],
                'Attack': [attack],
                'Defense': [defense],
                'Sp. Atk': [sp_atk],
                'Sp. Def': [sp_def],
                'Speed': [speed],
                'Type 1': [type1],
                'Type 2': [type2],
                'Generation': [generation],
                'Offensive_Total': [offensive_total],
                'Defensive_Total': [defensive_total],
                'Attack_Defense_Ratio': [attack_defense_ratio],
                'Speed_Total_Ratio': [speed_total_ratio]
            })
            
            # Encode categorical features using the same encoders
            for col in preprocessor.categorical_features:
                if col in input_data.columns and col in preprocessor.label_encoders:
                    le = preprocessor.label_encoders[col]
                    try:
                        input_data[col] = le.transform(input_data[col].astype(str))
                    except ValueError:
                        # Handle unseen categories
                        input_data[col] = 0  # Default value
            
            # Select only the features used in training
            input_data = input_data[preprocessor.feature_names]
            
            # Scale features
            input_scaled = preprocessor.scaler.transform(input_data)
            
            # Make prediction
            prediction = trainer.best_model.predict(input_scaled)[0]
            probability = trainer.best_model.predict_proba(input_scaled)[0][1]
            
            print("\n" + "*"*60)
            if prediction == 1:
                print(f"   {name if name else 'This Pokemon'} is LEGENDARY!")
                print(f"   Legendary Probability: {probability*100:.1f}%")
            else:
                print(f"   {name if name else 'This Pokemon'} is NOT Legendary (Normal Pokemon)")
                print(f"   Legendary Probability: {probability*100:.1f}%")
            print("*"*60)
            
            # Show model confidence
            f1 = trainer.results[trainer.best_model_name]['F1-Score']
            confidence = "High" if f1 > 0.9 else "Medium" if f1 > 0.7 else "Low"
            print(f"\n   Model Confidence: {confidence} (F1-Score = {f1:.3f})")
            
        except ValueError as e:
            print(f"Invalid input: {e}")
            print("   Please enter numeric values where expected.")
        except KeyboardInterrupt:
            print("\n\nExiting prediction mode...")
            break
        except Exception as e:
            print(f"An error occurred: {e}")

# ============================================================================
# SECTION 8: MAIN APPLICATION
# ============================================================================

def main():
    """Main entry point"""
    print("""
               POKEMON LEGENDARY PREDICTION SYSTEM               
                  Gotta Predict 'Em All!                         

    """)
    
    print(f"\nLooking for dataset at: {DATASET_PATH}")
    
    # Setup directories
    setup_directories()
    
    # Load data
    df = load_pokemon_data()
    if df is None:
        print("\nFailed to load dataset. Please check the path and try again.")
        print("   Current path in code:", DATASET_PATH)
        return
    
    # Initialize preprocessor
    preprocessor = PokemonDataPreprocessor(test_size=0.2, random_state=42)
    
    # Explore data
    preprocessor.explore_data(df)
    
    # Plot type distribution
    plot_type_distribution(df)
    
    # Handle missing values
    df_clean = preprocessor.handle_missing_values(df)
    
    # Create new features
    df_feat = preprocessor.create_features(df_clean)
    
    # Encode categorical features
    df_encoded = preprocessor.encode_categorical(df_feat)
    
    # Prepare features
    X, y = preprocessor.prepare_features(df_encoded)
    
    # Split and scale
    X_train, X_test, y_train, y_test = preprocessor.split_and_scale(X, y)
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Add models
    trainer.add_model("Logistic Regression", LogisticRegressionModel())
    trainer.add_model("Random Forest", RandomForestModel())
    trainer.add_model("K-Nearest Neighbors", KNNModel(n_neighbors=5))
    
    # Train models
    trainer.train_all(X_train, y_train)
    
    # Evaluate models
    trainer.evaluate_all(X_test, y_test)
    
    # Cross-validation
    trainer.cross_validation(X_train, y_train)
    
    # Find best model
    best_name, best_f1 = trainer.get_best_model(metric='F1-Score')
    print("\n" + "="*60)
    print(f"BEST MODEL: {best_name} (F1-Score: {best_f1:.4f})")
    print("="*60)
    
    # Generate visualizations
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    plot_confusion_matrices(y_test, trainer.results)
    plot_roc_curves(y_test, trainer.results)
    plot_model_comparison(trainer.results)
    
    # Feature importance for Random Forest
    if "Random Forest" in trainer.models:
        plot_feature_importance(trainer.models["Random Forest"], preprocessor.feature_names)
    
    # Print classification reports
    print("\n" + "="*60)
    print("CLASSIFICATION REPORTS")
    print("="*60)
    
    for name, result in trainer.results.items():
        print(f"\n{name}:")
        print(classification_report(y_test, result['Predictions'],
                                   target_names=['Non-Legendary', 'Legendary']))
    
    # Generate summary report
    print("\n" + "="*60)
    print("PROJECT SUMMARY REPORT")
    print("="*60)
    
    print(f"\nDataset: Pokemon Stats Dataset")
    print(f"   Total Pokemon: {len(df)}")
    print(f"   Features: {len(preprocessor.feature_names)} (including engineered features)")
    print(f"   Classes: Non-Legendary ({sum(y==0)}), Legendary ({sum(y==1)})")
    
    print(f"\nModels Implemented:")
    print(f"   • Logistic Regression")
    print(f"   • Random Forest")
    print(f"   • K-Nearest Neighbors")
    
    print(f"\nPerformance Comparison:")
    print("-" * 70)
    print(f"{'Model':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'ROC-AUC':<10}")
    print("-" * 70)
    
    for name, results in trainer.results.items():
        print(f"{name:<20} {results['Accuracy']:<10.3f} {results['Precision']:<10.3f} "
              f"{results['Recall']:<10.3f} {results['F1-Score']:<10.3f} {results['ROC-AUC']:<10.3f}")
    
    print("\nAll plots saved in 'plots/' directory")
    print("Best model saved in memory (use interactive mode to test)")
    
    # Ask for interactive predictions
    print("\n" + "="*60)
    response = input("Would you like to try interactive predictions? (yes/no): ").strip().lower()
    if response in ['yes', 'y']:
        interactive_prediction(preprocessor, trainer, df)
    
    print("\n" + "="*60)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("="*60)

# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user. Exiting...")
        sys.exit(0)
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)