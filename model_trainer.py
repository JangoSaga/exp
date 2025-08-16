"""
Improved Model Training System for FloodML
This module handles model training with proper validation and evaluation.
"""

import os
import pickle
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Any
import joblib
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class FloodModelTrainer:
    """Enhanced model training class with comprehensive evaluation."""
    
    def __init__(self, data_dir: str = "data", model_dir: str = "models"):
        self.base_dir = Path(__file__).parent.absolute()
        self.data_dir = self.base_dir / data_dir
        self.model_dir = self.base_dir / model_dir
        
        # Create directories if they don't exist
        self.data_dir.mkdir(exist_ok=True)
        self.model_dir.mkdir(exist_ok=True)
        
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.scaler = StandardScaler()
        
    def load_data(self, filename: str = "training_data_final.csv") -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load training data from CSV file.
        
        Args:
            filename: Name of the training data file
            
        Returns:
            Tuple of (features_df, target_series)
        """
        try:
            data_path = self.data_dir / filename
            
            if not data_path.exists():
                raise FileNotFoundError(f"Training data file not found: {data_path}")
            
            logger.info(f"Loading training data from {data_path}")
            data = pd.read_csv(data_path)
            
            # Validate data structure
            expected_columns = ['temp', 'maxt', 'wspd', 'cloudcover', 'precip', 'humidity', 'precipcover', 'class']
            missing_columns = set(expected_columns) - set(data.columns)
            
            if missing_columns:
                raise ValueError(f"Missing columns in data: {missing_columns}")
            
            # Separate features and target
            X = data.drop('class', axis=1)
            y = data['class']
            
            logger.info(f"Data loaded successfully:")
            logger.info(f"  - Total samples: {len(data)}")
            logger.info(f"  - Features: {X.shape[1]}")
            logger.info(f"  - Flood samples: {sum(y == 1)}")
            logger.info(f"  - Non-flood samples: {sum(y == 0)}")
            logger.info(f"  - Class distribution: {y.value_counts().to_dict()}")
            
            # Check for missing values
            if X.isnull().sum().sum() > 0:
                logger.warning("Missing values detected in features:")
                logger.warning(X.isnull().sum())
                
                # Fill missing values with median
                X = X.fillna(X.median())
                logger.info("Missing values filled with median")
            
            return X, y
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def prepare_data(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, 
                    random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Prepare data for training with proper scaling.
        
        Args:
            X: Feature dataframe
            y: Target series
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        logger.info("Preparing data for training...")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale the features
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        
        logger.info(f"Data split:")
        logger.info(f"  - Training samples: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
        logger.info(f"  - Testing samples: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
        logger.info(f"  - Training class distribution: {y_train.value_counts().to_dict()}")
        logger.info(f"  - Testing class distribution: {y_test.value_counts().to_dict()}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_models(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
        """
        Train multiple models and compare their performance.
        
        Args:
            X_train: Training features
            y_train: Training target
            
        Returns:
            Dictionary of trained models
        """
        logger.info("Training multiple models...")
        
        # Define models to train
        models_to_train = {
            'RandomForest': RandomForestClassifier(
                n_estimators=100,
                criterion='entropy',
                random_state=42,
                n_jobs=-1
            ),
            'LogisticRegression': LogisticRegression(
                random_state=42,
                max_iter=1000
            ),
            'SVM': SVC(
                kernel='rbf',
                random_state=42,
                probability=True
            ),
            'KNN': KNeighborsClassifier(
                n_neighbors=5
            )
        }
        
        # Train each model and evaluate with cross-validation
        results = {}
        
        for model_name, model in models_to_train.items():
            logger.info(f"Training {model_name}...")
            
            try:
                # Train the model
                model.fit(X_train, y_train)
                
                # Cross-validation
                cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
                
                results[model_name] = {
                    'model': model,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'cv_scores': cv_scores
                }
                
                logger.info(f"{model_name} - CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
                
            except Exception as e:
                logger.error(f"Error training {model_name}: {str(e)}")
                continue
        
        self.models = results
        return results
    
    def hyperparameter_tuning(self, X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
        """
        Perform hyperparameter tuning for RandomForest (best performing model).
        
        Args:
            X_train: Training features
            y_train: Training target
            
        Returns:
            Best RandomForest model
        """
        logger.info("Performing hyperparameter tuning for RandomForest...")
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'criterion': ['gini', 'entropy']
        }
        
        # Initialize RandomForest
        rf = RandomForestClassifier(random_state=42, n_jobs=-1)
        
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            estimator=rf,
            param_grid=param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def evaluate_model(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series, 
                      model_name: str = "Model") -> Dict[str, float]:
        """
        Comprehensive model evaluation.
        
        Args:
            model: Trained model
            X_test: Testing features
            y_test: Testing target
            model_name: Name of the model for logging
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Evaluating {model_name}...")
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred)
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
        
        # Log results
        logger.info(f"{model_name} Performance:")
        for metric, value in metrics.items():
            logger.info(f"  - {metric.capitalize()}: {value:.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        logger.info(f"Confusion Matrix:\n{cm}")
        
        # Classification report
        logger.info(f"Classification Report:\n{classification_report(y_test, y_pred)}")
        
        return metrics
    
    def select_best_model(self, X_test: pd.DataFrame, y_test: pd.Series) -> Tuple[Any, str]:
        """
        Select the best performing model based on test set performance.
        
        Args:
            X_test: Testing features
            y_test: Testing target
            
        Returns:
            Tuple of (best_model, best_model_name)
        """
        logger.info("Selecting best model...")
        
        best_score = 0
        best_model = None
        best_model_name = None
        
        for model_name, model_info in self.models.items():
            model = model_info['model']
            metrics = self.evaluate_model(model, X_test, y_test, model_name)
            
            # Use F1 score as the primary metric (good for imbalanced datasets)
            score = metrics['f1_score']
            
            if score > best_score:
                best_score = score
                best_model = model
                best_model_name = model_name
        
        logger.info(f"Best model: {best_model_name} with F1 score: {best_score:.4f}")
        
        self.best_model = best_model
        self.best_model_name = best_model_name
        
        return best_model, best_model_name
    
    def save_model(self, model: Any = None, filename: str = None) -> str:
        """
        Save the trained model and scaler.
        
        Args:
            model: Model to save (uses best_model if None)
            filename: Filename for the model (auto-generated if None)
            
        Returns:
            Path to saved model file
        """
        if model is None:
            model = self.best_model
        
        if model is None:
            raise ValueError("No model to save. Train a model first.")
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"flood_model_{timestamp}.pickle"
        
        model_path = self.model_dir / filename
        scaler_path = self.model_dir / f"scaler_{filename}"
        
        try:
            # Save model
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            
            # Save scaler
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)
            
            # Also save as 'model.pickle' for compatibility with existing app
            legacy_path = self.model_dir / 'model.pickle'
            with open(legacy_path, 'wb') as f:
                pickle.dump(model, f)
            
            logger.info(f"Model saved to: {model_path}")
            logger.info(f"Scaler saved to: {scaler_path}")
            logger.info(f"Legacy model saved to: {legacy_path}")
            
            return str(model_path)
            
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise
    
    def load_model(self, model_path: str, scaler_path: str = None) -> Any:
        """
        Load a trained model and scaler.
        
        Args:
            model_path: Path to the model file
            scaler_path: Path to the scaler file
            
        Returns:
            Loaded model
        """
        try:
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            
            if scaler_path and Path(scaler_path).exists():
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
            
            logger.info(f"Model loaded from: {model_path}")
            return model
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def train_complete_pipeline(self, data_file: str = "training_data_final.csv", 
                               tune_hyperparameters: bool = True) -> str:
        """
        Complete training pipeline.
        
        Args:
            data_file: Training data file
            tune_hyperparameters: Whether to perform hyperparameter tuning
            
        Returns:
            Path to saved model
        """
        logger.info("Starting complete training pipeline...")
        
        try:
            # 1. Load data
            X, y = self.load_data(data_file)
            
            # 2. Prepare data
            X_train, X_test, y_train, y_test = self.prepare_data(X, y)
            
            # 3. Train multiple models
            self.train_models(X_train, y_train)
            
            # 4. Select best model
            best_model, best_model_name = self.select_best_model(X_test, y_test)
            
            # 5. Hyperparameter tuning for the best model (if RandomForest)
            if tune_hyperparameters and best_model_name == 'RandomForest':
                logger.info("Performing hyperparameter tuning...")
                tuned_model = self.hyperparameter_tuning(X_train, y_train)
                
                # Evaluate tuned model
                tuned_metrics = self.evaluate_model(tuned_model, X_test, y_test, "Tuned RandomForest")
                original_metrics = self.evaluate_model(best_model, X_test, y_test, f"Original {best_model_name}")
                
                # Use tuned model if it's better
                if tuned_metrics['f1_score'] > original_metrics['f1_score']:
                    best_model = tuned_model
                    logger.info("Using tuned model as it performs better")
                else:
                    logger.info("Using original model as tuning didn't improve performance")
            
            # 6. Save the best model
            self.best_model = best_model
            self.best_model_name = best_model_name
            model_path = self.save_model(best_model)
            
            logger.info("Training pipeline completed successfully!")
            return model_path
            
        except Exception as e:
            logger.error(f"Error in training pipeline: {str(e)}")
            raise


def main():
    """Main function to run model training."""
    print("FloodML Model Training System")
    print("=" * 40)
    
    trainer = FloodModelTrainer()
    
    try:
        # Check if training data exists
        training_data_path = trainer.data_dir / "training_data_final.csv"
        if not training_data_path.exists():
            print(f"ERROR: Training data not found at {training_data_path}")
            print("Please run the data collection script first")
            return
        
        # Run complete training pipeline
        model_path = trainer.train_complete_pipeline(
            data_file="training_data_final.csv",
            tune_hyperparameters=True
        )
        
        print(f"\nModel training completed successfully!")
        print(f"Best model: {trainer.best_model_name}")
        print(f"Model saved to: {model_path}")
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"Error during training: {str(e)}")
        logger.error(f"Main execution error: {str(e)}")


if __name__ == "__main__":
    main()