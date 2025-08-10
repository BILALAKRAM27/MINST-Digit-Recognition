"""
MNIST Digit Recognition Models
==============================

This module contains model definitions and utility functions for MNIST digit classification.
Includes both traditional machine learning and deep learning approaches.

Author: [Your Name]
Date: [Current Date]
"""

import numpy as np
import tensorflow as tf
import keras
from keras import layers
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

class MNISTDataProcessor:
    """
    Handles all data preprocessing operations for MNIST dataset
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def load_data(self):
        """Load MNIST dataset from Keras"""
        print("Loading MNIST dataset...")
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
        
        print(f"Training data: {x_train.shape}")
        print(f"Test data: {x_test.shape}")
        print(f"Classes: {len(np.unique(y_train))}")
        
        return (x_train, y_train), (x_test, y_test)
    
    def preprocess_for_ml(self, x_train, x_test, normalize=True, standardize=True):
        """
        Preprocess data for traditional ML models (Logistic Regression)
        
        Args:
            x_train: Training images
            x_test: Test images
            normalize: Whether to normalize pixel values to [0,1]
            standardize: Whether to standardize features (mean=0, std=1)
        
        Returns:
            Preprocessed training and test data
        """
        # Flatten images to 1D vectors
        x_train_flat = x_train.reshape(x_train.shape[0], -1)
        x_test_flat = x_test.reshape(x_test.shape[0], -1)
        
        if normalize:
            x_train_flat = x_train_flat.astype('float32') / 255.0
            x_test_flat = x_test_flat.astype('float32') / 255.0
        
        if standardize:
            x_train_flat = self.scaler.fit_transform(x_train_flat)
            x_test_flat = self.scaler.transform(x_test_flat)
            self.is_fitted = True
        
        return x_train_flat, x_test_flat
    
    def preprocess_for_cnn(self, x_train, x_test, y_train, y_test):
        """
        Preprocess data for CNN models
        
        Args:
            x_train, x_test: Training and test images
            y_train, y_test: Training and test labels
        
        Returns:
            Preprocessed data ready for CNN training
        """
        # Normalize pixel values to [0, 1]
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0
        
        # Reshape for CNN (add channel dimension)
        x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
        x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)
        
        # Convert labels to categorical
        y_train_cat = keras.utils.to_categorical(y_train, 10)
        y_test_cat = keras.utils.to_categorical(y_test, 10)
        
        return x_train, x_test, y_train_cat, y_test_cat


class LogisticRegressionClassifier:
    """
    Wrapper class for Logistic Regression model
    """
    
    def __init__(self, max_iter=1000, random_state=42):
        self.model = LogisticRegression(max_iter=max_iter, random_state=random_state, solver='lbfgs')
        self.is_trained = False
    
    def train(self, x_train, y_train):
        """Train the logistic regression model"""
        print("Training Logistic Regression model...")
        self.model.fit(x_train, y_train)
        self.is_trained = True
        print("Training completed!")
    
    def predict(self, x_data):
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(x_data)
    
    def evaluate(self, x_data, y_true):
        """Evaluate model performance"""
        predictions = self.predict(x_data)
        accuracy = accuracy_score(y_true, predictions)
        return accuracy, predictions
    
    def save_model(self, filepath):
        """Save the trained model"""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model"""
        self.model = joblib.load(filepath)
        self.is_trained = True
        print(f"Model loaded from {filepath}")


class CNNClassifier:
    """
    Convolutional Neural Network for MNIST classification
    """
    
    def __init__(self):
        self.model = None
        self.history = None
        self.is_compiled = False
        self.is_trained = False
    
    def build_model(self, input_shape=(28, 28, 1), num_classes=10):
        """
        Build CNN architecture
        
        Architecture:
        - 3 Convolutional blocks (Conv2D + MaxPooling + Dropout)
        - 2 Dense layers with dropout
        - Output layer with softmax
        """
        self.model = keras.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, name='conv1'),
            layers.MaxPooling2D((2, 2), name='pool1'),
            layers.Dropout(0.25, name='dropout1'),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu', name='conv2'),
            layers.MaxPooling2D((2, 2), name='pool2'),
            layers.Dropout(0.25, name='dropout2'),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu', name='conv3'),
            layers.Dropout(0.25, name='dropout3'),
            
            # Dense Layers
            layers.Flatten(name='flatten'),
            layers.Dense(512, activation='relu', name='dense1'),
            layers.Dropout(0.5, name='dropout4'),
            layers.Dense(256, activation='relu', name='dense2'),
            layers.Dropout(0.5, name='dropout5'),
            layers.Dense(num_classes, activation='softmax', name='output')
        ])
        
        print("CNN Model Architecture:")
        self.model.summary()
        return self.model
    
    def compile_model(self, optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy']):
        """Compile the model with specified parameters"""
        if self.model is None:
            raise ValueError("Model must be built before compilation")
        
        self.model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        self.is_compiled = True
        print("Model compiled successfully!")
    
    def train(self, x_train, y_train, x_val=None, y_val=None, epochs=10, batch_size=128, 
              use_augmentation=True, callbacks=None):
        """
        Train the CNN model
        
        Args:
            x_train, y_train: Training data and labels
            x_val, y_val: Validation data and labels
            epochs: Number of training epochs
            batch_size: Training batch size
            use_augmentation: Whether to use data augmentation
            callbacks: List of Keras callbacks
        """
        if not self.is_compiled:
            raise ValueError("Model must be compiled before training")
        
        # Set up data augmentation if requested
        if use_augmentation:
            print("Training with Keras augmentation layers...")
            data_augmentation = keras.Sequential([
                layers.RandomRotation(0.1),
                layers.RandomZoom(0.1),
                layers.RandomTranslation(0.1, 0.1),
            ], name='data_augmentation')

            batch_size_local = batch_size
            train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
            train_ds = train_ds.shuffle(10000).batch(batch_size_local).map(
                lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE
            ).prefetch(tf.data.AUTOTUNE)

            val_ds = None
            if x_val is not None and y_val is not None:
                val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(batch_size_local).prefetch(tf.data.AUTOTUNE)

            self.history = self.model.fit(
                train_ds,
                epochs=epochs,
                validation_data=val_ds,
                callbacks=callbacks,
                verbose=1
            )
        else:
            print("Training without data augmentation...")
            self.history = self.model.fit(
                x_train,
                y_train,
                batch_size=batch_size,
                epochs=epochs,
                validation_data=(x_val, y_val) if x_val is not None else None,
                callbacks=callbacks,
                verbose=1
            )
        
        self.is_trained = True
        print("Training completed!")
        return self.history
    
    def predict(self, x_data):
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(x_data, verbose=0)
    
    def evaluate(self, x_data, y_true):
        """
        Evaluate model performance
        
        Args:
            x_data: Input data
            y_true: True labels (can be categorical or integer)
        
        Returns:
            accuracy: Model accuracy
            predictions: Model predictions (class indices)
        """
        pred_probs = self.predict(x_data)
        predictions = np.argmax(pred_probs, axis=1)
        
        # Handle both categorical and integer labels
        if y_true.ndim > 1:  # Categorical labels
            y_true_int = np.argmax(y_true, axis=1)
        else:  # Integer labels
            y_true_int = y_true
        
        accuracy = accuracy_score(y_true_int, predictions)
        return accuracy, predictions
    
    def save_model(self, filepath):
        """Save the trained model"""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model"""
        self.model = keras.models.load_model(filepath)
        self.is_trained = True
        self.is_compiled = True
        print(f"Model loaded from {filepath}")


class ModelEvaluator:
    """
    Utility class for model evaluation and visualization
    """
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, class_names=None, title="Confusion Matrix", 
                            figsize=(8, 6), save_path=None):
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: List of class names
            title: Plot title
            figsize: Figure size
            save_path: Path to save the plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(title)
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_training_curves(history, save_path=None):
        """
        Plot training and validation curves
        
        Args:
            history: Keras training history object
            save_path: Path to save the plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy plot
        ax1.plot(history.history['accuracy'], label='Training Accuracy', marker='o')
        if 'val_accuracy' in history.history:
            ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', marker='s')
        ax1.set_title('Model Accuracy Over Epochs')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Loss plot
        ax2.plot(history.history['loss'], label='Training Loss', marker='o')
        if 'val_loss' in history.history:
            ax2.plot(history.history['val_loss'], label='Validation Loss', marker='s')
        ax2.set_title('Model Loss Over Epochs')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_sample_predictions(model, x_data, y_true, model_name="Model", 
                              n_samples=10, save_path=None):
        """
        Plot sample predictions with true vs predicted labels
        
        Args:
            model: Trained model (CNN or sklearn model)
            x_data: Input data
            y_true: True labels
            model_name: Name of the model for the title
            n_samples: Number of samples to display
            save_path: Path to save the plot
        """
        # Get random sample indices
        sample_indices = np.random.choice(len(x_data), n_samples, replace=False)
        
        # Distinguish Keras models (have 'evaluate') from sklearn models
        if hasattr(model, 'evaluate'):
            # Keras/TensorFlow model
            x_sample = x_data[sample_indices]
            pred_probs = model.predict(x_sample, verbose=0)
            predictions = np.argmax(pred_probs, axis=1)
            images = x_sample
            if images.ndim == 4:  # Remove channel dimension if present
                images = images.squeeze(-1)
        else:
            # Sklearn model
            if x_data.ndim > 2:  # Image data needs flattening
                x_sample = x_data[sample_indices].reshape(len(sample_indices), -1)
            else:
                x_sample = x_data[sample_indices]
            predictions = model.predict(x_sample)
            images = x_data[sample_indices]
            if images.ndim == 4:  # Remove channel dimension if present
                images = images.squeeze(-1)
        
        # Create the plot
        rows = 2
        cols = n_samples // rows
        fig, axes = plt.subplots(rows, cols, figsize=(15, 6))
        fig.suptitle(f'{model_name} - Sample Predictions', fontsize=16)
        
        for i, ax in enumerate(axes.flat):
            ax.imshow(images[i], cmap='gray')
            true_label = y_true[sample_indices[i]]
            pred_label = predictions[i]
            
            # Color coding: green for correct, red for incorrect
            color = 'green' if true_label == pred_label else 'red'
            ax.set_title(f'True: {true_label}, Pred: {pred_label}', 
                        color=color, fontweight='bold')
            ax.axis('off')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def generate_classification_report(y_true, y_pred, class_names=None):
        """
        Generate and print classification report
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: List of class names
        """
        report = classification_report(y_true, y_pred, 
                                     target_names=class_names, 
                                     digits=4)
        print("Classification Report:")
        print("-" * 50)
        print(report)
        return report


def create_callbacks(patience=3, min_lr=0.0001):
    """
    Create standard callbacks for CNN training
    
    Args:
        patience: Patience for early stopping and learning rate reduction
        min_lr: Minimum learning rate
    
    Returns:
        List of Keras callbacks
    """
    # Ensure models directory exists for checkpoints
    os.makedirs('models', exist_ok=True)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=patience-1,
            min_lr=min_lr,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            os.path.join('models', 'best_model.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    return callbacks


def compare_models(models_dict, x_test, y_test):
    """
    Compare multiple models and display results
    
    Args:
        models_dict: Dictionary with model names as keys and (model, predictions) as values
        x_test: Test data
        y_test: Test labels
    """
    print("\n" + "="*60)
    print("MODEL COMPARISON RESULTS")
    print("="*60)
    
    results = {}
    
    for model_name, (model, predictions) in models_dict.items():
        if hasattr(model, 'evaluate') and hasattr(model, 'is_trained'):
            # Custom model classes
            accuracy, _ = model.evaluate(x_test, y_test)
        else:
            # Direct accuracy calculation
            if y_test.ndim > 1:  # Categorical labels
                y_test_int = np.argmax(y_test, axis=1)
            else:
                y_test_int = y_test
            accuracy = accuracy_score(y_test_int, predictions)
        
        results[model_name] = accuracy
        print(f"{model_name:25} | Test Accuracy: {accuracy:.4f} ({accuracy:.2%})")
    
    # Find best model
    best_model = max(results, key=results.get)
    print(f"\nBest Model: {best_model} with {results[best_model]:.4f} accuracy")
    
    return results


# Example usage and testing functions
def demo_logistic_regression():
    """Demonstrate Logistic Regression usage"""
    print("Demo: Logistic Regression Classifier")
    
    # Initialize components
    processor = MNISTDataProcessor()
    lr_classifier = LogisticRegressionClassifier()
    
    # Load and preprocess data
    (x_train, y_train), (x_test, y_test) = processor.load_data()
    x_train_processed, x_test_processed = processor.preprocess_for_ml(x_train, x_test)
    
    # Train model
    lr_classifier.train(x_train_processed, y_train)
    
    # Evaluate
    train_acc, _ = lr_classifier.evaluate(x_train_processed, y_train)
    test_acc, test_pred = lr_classifier.evaluate(x_test_processed, y_test)
    
    print(f"Training Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    
    return lr_classifier, test_pred


def demo_cnn():
    """Demonstrate CNN usage"""
    print("Demo: CNN Classifier")
    
    # Initialize components
    processor = MNISTDataProcessor()
    cnn_classifier = CNNClassifier()
    
    # Load and preprocess data
    (x_train, y_train), (x_test, y_test) = processor.load_data()
    x_train_cnn, x_test_cnn, y_train_cat, y_test_cat = processor.preprocess_for_cnn(
        x_train, x_test, y_train, y_test
    )
    
    # Build and compile model
    cnn_classifier.build_model()
    cnn_classifier.compile_model()
    
    # Create callbacks
    callbacks = create_callbacks()
    
    # Train model
    history = cnn_classifier.train(
        x_train_cnn, y_train_cat,
        x_test_cnn, y_test_cat,
        epochs=5,  # Reduced for demo
        callbacks=callbacks
    )
    
    # Evaluate
    test_acc, test_pred = cnn_classifier.evaluate(x_test_cnn, y_test)
    
    print(f"Test Accuracy: {test_acc:.4f}")
    
    return cnn_classifier, test_pred, history


if __name__ == "__main__":
    print("MNIST Model Definitions Module")
    print("This module contains all the necessary classes and functions")
    print("for MNIST digit recognition using both traditional ML and deep learning.")
    print("\nRun the main training script or notebook to see these models in action!")