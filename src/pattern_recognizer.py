"""
Pattern recognition module for Kolam designs using TensorFlow/Keras.
Handles classification, symmetry detection, and deep learning-based analysis.
"""

import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import List, Tuple, Dict, Any, Optional
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import json
import os

from .utils import GeometricUtils, MathUtils, load_config

class KolamPatternClassifier:
    """Deep learning classifier for Kolam patterns."""

    def __init__(self, input_shape: Tuple[int, int, int] = (224, 224, 3), 
                 num_classes: int = 13, config: Dict[str, Any] = None):
        """Initialize the pattern classifier."""
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.config = config or load_config()
        self.model = None
        self.label_encoder = LabelEncoder()
        self.history = None

        # Kolam pattern categories based on traditional classification
        self.pattern_categories = [
            'sikku_kolam',      # Interlaced patterns
            'kambi_kolam',      # Wire/line patterns  
            'pulli_kolam',      # Dot-based patterns
            'neli_kolam',       # Paddy/grain patterns
            'padi_kolam',       # Simple line patterns
            'margazhi_kolam',   # Festival patterns
            'geometric_basic',  # Basic geometric shapes
            'geometric_complex', # Complex geometric patterns
            'floral_motifs',    # Flower-based designs
            'animal_motifs',    # Animal-inspired patterns
            'symmetrical_4fold', # 4-fold symmetry patterns
            'symmetrical_radial', # Radial symmetry patterns
            'freeform'          # Non-geometric freeform patterns
        ]

    def build_model(self, model_type: str = 'efficientnet') -> keras.Model:
        """Build the classification model."""
        if model_type == 'efficientnet':
            return self._build_efficientnet_model()
        elif model_type == 'custom_cnn':
            return self._build_custom_cnn()
        elif model_type == 'resnet':
            return self._build_resnet_model()
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def _build_efficientnet_model(self) -> keras.Model:
        """Build EfficientNet-based model for pattern classification."""
        # Load pre-trained EfficientNetB4 without top layers
        base_model = tf.keras.applications.EfficientNetB4(
            weights='imagenet',
            include_top=False,
            input_shape=self.input_shape
        )

        # Freeze base model initially
        base_model.trainable = False

        # Add custom classification head
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='softmax', name='predictions')
        ])

        return model

    def _build_custom_cnn(self) -> keras.Model:
        """Build custom CNN model optimized for geometric patterns."""
        model = keras.Sequential([
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Second convolutional block  
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Fourth convolutional block
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Dense layers
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        return model

    def _build_resnet_model(self) -> keras.Model:
        """Build ResNet-based model."""
        base_model = tf.keras.applications.ResNet50V2(
            weights='imagenet',
            include_top=False,
            input_shape=self.input_shape
        )

        base_model.trainable = False

        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dense(1024, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        return model

    def compile_model(self, learning_rate: float = 0.001) -> None:
        """Compile the model with appropriate loss and metrics."""
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")

        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_3_accuracy']
        )

    def prepare_data(self, X: np.ndarray, y: np.ndarray, validation_split: float = 0.2) -> Tuple:
        """Prepare data for training."""
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        y_categorical = keras.utils.to_categorical(y_encoded, self.num_classes)

        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y_categorical, test_size=validation_split, 
            stratify=y_encoded, random_state=42
        )

        return X_train, X_val, y_train, y_val

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              epochs: int = 50, batch_size: int = 32) -> keras.callbacks.History:
        """Train the model."""
        if self.model is None:
            raise ValueError("Model not compiled. Call build_model() and compile_model() first.")

        # Data augmentation
        train_datagen = keras.preprocessing.image.ImageDataGenerator(
            rotation_range=45,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            vertical_flip=True,
            fill_mode='nearest'
        )

        val_datagen = keras.preprocessing.image.ImageDataGenerator()

        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                'models/best_kolam_model.h5',
                monitor='val_accuracy',
                save_best_only=True
            )
        ]

        # Train model
        self.history = self.model.fit(
            train_datagen.flow(X_train, y_train, batch_size=batch_size),
            steps_per_epoch=len(X_train) // batch_size,
            epochs=epochs,
            validation_data=val_datagen.flow(X_val, y_val, batch_size=batch_size),
            validation_steps=len(X_val) // batch_size,
            callbacks=callbacks,
            verbose=1
        )

        return self.history

    def predict_pattern(self, image: np.ndarray) -> Dict[str, Any]:
        """Predict pattern type for a single image."""
        if self.model is None:
            raise ValueError("Model not loaded. Call build_model() and load weights or train first.")

        # Preprocess image
        if len(image.shape) == 3 and image.shape[2] == 3:
            processed_image = cv2.resize(image, self.input_shape[:2])
        else:
            # Convert grayscale to RGB
            processed_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            processed_image = cv2.resize(processed_image, self.input_shape[:2])

        processed_image = processed_image.astype(np.float32) / 255.0
        processed_image = np.expand_dims(processed_image, axis=0)

        # Make prediction
        predictions = self.model.predict(processed_image, verbose=0)

        # Get top predictions
        top_indices = np.argsort(predictions[0])[::-1][:5]

        results = {
            'top_prediction': {
                'class': self.pattern_categories[top_indices[0]],
                'confidence': float(predictions[0][top_indices[0]])
            },
            'top_5_predictions': []
        }

        for idx in top_indices:
            results['top_5_predictions'].append({
                'class': self.pattern_categories[idx],
                'confidence': float(predictions[0][idx])
            })

        return results

    def save_model(self, filepath: str) -> None:
        """Save the trained model."""
        if self.model is None:
            raise ValueError("No model to save.")

        self.model.save(filepath)

        # Save label encoder
        label_encoder_path = filepath.replace('.h5', '_label_encoder.json')
        with open(label_encoder_path, 'w') as f:
            json.dump({
                'classes': self.label_encoder.classes_.tolist(),
                'pattern_categories': self.pattern_categories
            }, f)

    def load_model(self, filepath: str) -> None:
        """Load a pre-trained model."""
        self.model = keras.models.load_model(filepath)

        # Load label encoder
        label_encoder_path = filepath.replace('.h5', '_label_encoder.json')
        if os.path.exists(label_encoder_path):
            with open(label_encoder_path, 'r') as f:
                data = json.load(f)
                self.label_encoder.classes_ = np.array(data['classes'])
                self.pattern_categories = data['pattern_categories']

class GeometricFeatureExtractor:
    """Extract geometric features from Kolam patterns for analysis."""

    def __init__(self):
        """Initialize the feature extractor."""
        pass

    def extract_features(self, image: np.ndarray, dots: List[Tuple[float, float]] = None,
                        contours: List[np.ndarray] = None) -> Dict[str, Any]:
        """Extract comprehensive geometric features from a Kolam pattern."""
        features = {}

        # Basic image features
        features.update(self._extract_image_features(image))

        # Dot-based features
        if dots:
            features.update(self._extract_dot_features(dots))

        # Contour-based features
        if contours:
            features.update(self._extract_contour_features(contours))

        # Symmetry features
        if dots:
            features.update(self._extract_symmetry_features(dots))

        return features

    def _extract_image_features(self, image: np.ndarray) -> Dict[str, Any]:
        """Extract basic image-level features."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Statistical features
        features = {
            'image_mean': float(np.mean(gray)),
            'image_std': float(np.std(gray)),
            'image_entropy': self._calculate_entropy(gray),
            'edge_density': self._calculate_edge_density(gray),
        }

        return features

    def _extract_dot_features(self, dots: List[Tuple[float, float]]) -> Dict[str, Any]:
        """Extract features related to dot distribution."""
        if len(dots) < 2:
            return {'dot_count': len(dots)}

        dots_array = np.array(dots)

        # Distance-based features
        distances = []
        for i in range(len(dots)):
            for j in range(i + 1, len(dots)):
                dist = GeometricUtils.euclidean_distance(dots[i], dots[j])
                distances.append(dist)

        distances = np.array(distances)

        features = {
            'dot_count': len(dots),
            'mean_dot_distance': float(np.mean(distances)),
            'std_dot_distance': float(np.std(distances)),
            'min_dot_distance': float(np.min(distances)),
            'max_dot_distance': float(np.max(distances)),
        }

        # Spatial distribution features
        centroid = np.mean(dots_array, axis=0)
        distances_to_center = [
            GeometricUtils.euclidean_distance(dot, tuple(centroid))
            for dot in dots
        ]

        features.update({
            'centroid_x': float(centroid[0]),
            'centroid_y': float(centroid[1]),
            'mean_distance_to_center': float(np.mean(distances_to_center)),
            'std_distance_to_center': float(np.std(distances_to_center)),
        })

        return features

    def _extract_contour_features(self, contours: List[np.ndarray]) -> Dict[str, Any]:
        """Extract features from contour analysis."""
        if not contours:
            return {'contour_count': 0}

        areas = [cv2.contourArea(contour) for contour in contours]
        perimeters = [cv2.arcLength(contour, True) for contour in contours]

        # Circularity for each contour
        circularities = []
        for i, contour in enumerate(contours):
            if perimeters[i] > 0:
                circularity = 4 * np.pi * areas[i] / (perimeters[i] ** 2)
                circularities.append(circularity)

        features = {
            'contour_count': len(contours),
            'total_area': float(sum(areas)),
            'mean_contour_area': float(np.mean(areas)),
            'std_contour_area': float(np.std(areas)),
            'total_perimeter': float(sum(perimeters)),
            'mean_perimeter': float(np.mean(perimeters)),
            'mean_circularity': float(np.mean(circularities)) if circularities else 0.0,
        }

        return features

    def _extract_symmetry_features(self, dots: List[Tuple[float, float]]) -> Dict[str, Any]:
        """Extract symmetry-related features."""
        if len(dots) < 3:
            return {'rotational_symmetry_order': 1, 'symmetry_score': 0.0}

        # Calculate center
        center = (
            sum(p[0] for p in dots) / len(dots),
            sum(p[1] for p in dots) / len(dots)
        )

        # Rotational symmetry analysis
        rotational_analysis = MathUtils.detect_rotational_symmetry(dots, center)

        # Reflection symmetry analysis
        symmetry_lines = GeometricUtils.detect_symmetry_lines(dots)

        features = {
            'rotational_symmetry_order': rotational_analysis['order'],
            'rotational_symmetry_score': rotational_analysis['score'],
            'reflection_symmetry_count': len(symmetry_lines),
        }

        if symmetry_lines:
            features['mean_reflection_score'] = float(
                np.mean([line['score'] for line in symmetry_lines])
            )
        else:
            features['mean_reflection_score'] = 0.0

        return features

    def _calculate_entropy(self, image: np.ndarray) -> float:
        """Calculate image entropy."""
        histogram, _ = np.histogram(image, bins=256, range=(0, 256))
        histogram = histogram / histogram.sum()
        histogram = histogram[histogram > 0]  # Remove zero entries
        entropy = -np.sum(histogram * np.log2(histogram))
        return float(entropy)

    def _calculate_edge_density(self, image: np.ndarray) -> float:
        """Calculate edge density using Canny edge detection."""
        edges = cv2.Canny(image, 50, 150)
        edge_pixels = np.sum(edges > 0)
        total_pixels = image.size
        return float(edge_pixels / total_pixels)

def create_synthetic_training_data(num_samples: int = 1000, 
                                 image_size: Tuple[int, int] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """Create synthetic training data for model development."""
    print(f"Creating {num_samples} synthetic Kolam patterns...")

    X = []
    y = []

    pattern_types = [
        'geometric_basic', 'geometric_complex', 'symmetrical_4fold', 
        'symmetrical_radial', 'pulli_kolam', 'freeform'
    ]

    for i in range(num_samples):
        pattern_type = np.random.choice(pattern_types)

        # Create synthetic pattern based on type
        if pattern_type == 'geometric_basic':
            img = create_basic_geometric_pattern(image_size)
        elif pattern_type == 'geometric_complex':
            img = create_complex_geometric_pattern(image_size)
        elif pattern_type == 'symmetrical_4fold':
            img = create_4fold_symmetric_pattern(image_size)
        elif pattern_type == 'symmetrical_radial':
            img = create_radial_symmetric_pattern(image_size)
        elif pattern_type == 'pulli_kolam':
            img = create_pulli_pattern(image_size)
        else:  # freeform
            img = create_freeform_pattern(image_size)

        X.append(img)
        y.append(pattern_type)

    return np.array(X), np.array(y)

def create_basic_geometric_pattern(size: Tuple[int, int]) -> np.ndarray:
    """Create a basic geometric pattern."""
    img = np.ones((size[1], size[0], 3), dtype=np.uint8) * 255
    center = (size[0] // 2, size[1] // 2)

    # Draw concentric shapes
    for i, radius in enumerate(range(20, min(size) // 3, 25)):
        color = (0, 0, 0) if i % 2 == 0 else (100, 100, 100)
        cv2.circle(img, center, radius, color, 2)

    # Add connecting lines
    for angle in np.linspace(0, 2*np.pi, 8, endpoint=False):
        x_end = int(center[0] + (min(size) // 3 - 10) * np.cos(angle))
        y_end = int(center[1] + (min(size) // 3 - 10) * np.sin(angle))
        cv2.line(img, center, (x_end, y_end), (0, 0, 0), 2)

    return img

def create_complex_geometric_pattern(size: Tuple[int, int]) -> np.ndarray:
    """Create a complex geometric pattern."""
    img = np.ones((size[1], size[0], 3), dtype=np.uint8) * 255
    center = (size[0] // 2, size[1] // 2)

    # Draw multiple overlapping geometric shapes
    for i in range(6):
        angle = i * np.pi / 3
        offset_x = int(size[0] // 6 * np.cos(angle))
        offset_y = int(size[1] // 6 * np.sin(angle))
        shape_center = (center[0] + offset_x, center[1] + offset_y)

        # Draw polygon
        points = []
        for j in range(6):
            pt_angle = j * np.pi / 3 + angle
            pt_x = int(shape_center[0] + 30 * np.cos(pt_angle))
            pt_y = int(shape_center[1] + 30 * np.sin(pt_angle))
            points.append([pt_x, pt_y])

        points = np.array(points, np.int32)
        cv2.polylines(img, [points], True, (0, 0, 0), 2)

    return img

def create_4fold_symmetric_pattern(size: Tuple[int, int]) -> np.ndarray:
    """Create a 4-fold symmetric pattern."""
    img = np.ones((size[1], size[0], 3), dtype=np.uint8) * 255
    center = (size[0] // 2, size[1] // 2)

    # Create pattern in first quadrant, then replicate
    for angle in [0, np.pi/2, np.pi, 3*np.pi/2]:
        for r in range(20, 80, 20):
            x = int(center[0] + r * np.cos(angle + np.pi/4))
            y = int(center[1] + r * np.sin(angle + np.pi/4))
            cv2.circle(img, (x, y), 5, (0, 0, 0), -1)

            # Connect to center
            cv2.line(img, center, (x, y), (0, 0, 0), 1)

    return img

def create_radial_symmetric_pattern(size: Tuple[int, int]) -> np.ndarray:
    """Create a radial symmetric pattern."""
    img = np.ones((size[1], size[0], 3), dtype=np.uint8) * 255
    center = (size[0] // 2, size[1] // 2)

    # Draw radial lines and decorations
    for i in range(12):
        angle = i * np.pi / 6
        for r in range(30, 100, 15):
            x = int(center[0] + r * np.cos(angle))
            y = int(center[1] + r * np.sin(angle))
            cv2.circle(img, (x, y), 3, (0, 0, 0), -1)

    return img

def create_pulli_pattern(size: Tuple[int, int]) -> np.ndarray:
    """Create a pulli (dot-based) pattern."""
    img = np.ones((size[1], size[0], 3), dtype=np.uint8) * 255

    # Create grid of dots
    spacing = 30
    start_x = spacing
    start_y = spacing

    for y in range(start_y, size[1] - spacing, spacing):
        for x in range(start_x, size[0] - spacing, spacing):
            cv2.circle(img, (x, y), 4, (100, 100, 100), -1)

    # Connect dots with curves
    for y in range(start_y, size[1] - spacing, spacing):
        for x in range(start_x, size[0] - spacing - spacing, spacing):
            # Horizontal connections
            cv2.ellipse(img, (x + spacing//2, y), (spacing//2, 10), 0, 0, 180, (0, 0, 0), 2)

    return img

def create_freeform_pattern(size: Tuple[int, int]) -> np.ndarray:
    """Create a freeform pattern."""
    img = np.ones((size[1], size[0], 3), dtype=np.uint8) * 255

    # Draw random curved lines
    for _ in range(5):
        points = []
        for i in range(8):
            x = np.random.randint(20, size[0] - 20)
            y = np.random.randint(20, size[1] - 20)
            points.append([x, y])

        points = np.array(points, np.int32)
        cv2.polylines(img, [points], False, (0, 0, 0), 2)

    return img
