"""
Utility functions for Kolam pattern analysis and generation.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Any
import math
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN

class GeometricUtils:
    """Utility class for geometric operations."""

    @staticmethod
    def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        """Calculate Euclidean distance between two points."""
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    @staticmethod
    def angle_between_points(p1: Tuple[float, float], p2: Tuple[float, float], 
                           p3: Tuple[float, float]) -> float:
        """Calculate angle between three points (p2 is the vertex)."""
        v1 = (p1[0] - p2[0], p1[1] - p2[1])
        v2 = (p3[0] - p2[0], p3[1] - p2[1])

        dot_product = v1[0] * v2[0] + v1[1] * v2[1]
        magnitude1 = math.sqrt(v1[0]**2 + v1[1]**2)
        magnitude2 = math.sqrt(v2[0]**2 + v2[1]**2)

        if magnitude1 == 0 or magnitude2 == 0:
            return 0

        cos_angle = dot_product / (magnitude1 * magnitude2)
        cos_angle = max(-1, min(1, cos_angle))  # Clamp to avoid numerical errors

        return math.acos(cos_angle)

    @staticmethod
    def detect_symmetry_lines(points: List[Tuple[float, float]]) -> List[Dict[str, Any]]:
        """Detect potential lines of symmetry in a set of points."""
        if len(points) < 4:
            return []

        points = np.array(points)
        center = np.mean(points, axis=0)

        symmetry_lines = []

        # Check for vertical symmetry
        left_points = points[points[:, 0] < center[0]]
        right_points = points[points[:, 0] > center[0]]

        if len(left_points) > 0 and len(right_points) > 0:
            symmetry_score = GeometricUtils._calculate_symmetry_score(
                left_points, right_points, center, 'vertical'
            )
            if symmetry_score > 0.8:
                symmetry_lines.append({
                    'type': 'vertical',
                    'line': (center[0], 0, center[0], 1),
                    'score': symmetry_score
                })

        # Check for horizontal symmetry
        top_points = points[points[:, 1] < center[1]]
        bottom_points = points[points[:, 1] > center[1]]

        if len(top_points) > 0 and len(bottom_points) > 0:
            symmetry_score = GeometricUtils._calculate_symmetry_score(
                top_points, bottom_points, center, 'horizontal'
            )
            if symmetry_score > 0.8:
                symmetry_lines.append({
                    'type': 'horizontal',
                    'line': (0, center[1], 1, center[1]),
                    'score': symmetry_score
                })

        return symmetry_lines

    @staticmethod
    def _calculate_symmetry_score(points1: np.ndarray, points2: np.ndarray, 
                                center: np.ndarray, symmetry_type: str) -> float:
        """Calculate symmetry score between two sets of points."""
        if len(points1) == 0 or len(points2) == 0:
            return 0.0

        if symmetry_type == 'vertical':
            # Mirror points1 across vertical line
            mirrored = points1.copy()
            mirrored[:, 0] = 2 * center[0] - mirrored[:, 0]
        else:  # horizontal
            # Mirror points1 across horizontal line
            mirrored = points1.copy()
            mirrored[:, 1] = 2 * center[1] - mirrored[:, 1]

        # Find closest matches
        distances = []
        for mp in mirrored:
            min_dist = min([np.linalg.norm(mp - p2) for p2 in points2])
            distances.append(min_dist)

        avg_distance = np.mean(distances)
        max_possible_distance = np.max([np.linalg.norm(p - center) for p in points1])

        if max_possible_distance == 0:
            return 1.0

        return max(0, 1 - (avg_distance / max_possible_distance))

class ImageUtils:
    """Utility class for image processing operations."""

    @staticmethod
    def resize_image(image: np.ndarray, target_size: Tuple[int, int] = (512, 512)) -> np.ndarray:
        """Resize image while maintaining aspect ratio."""
        h, w = image.shape[:2]
        target_w, target_h = target_size

        # Calculate scaling factor to fit within target size
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        # Resize image
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Create new image with target size and paste resized image
        if len(image.shape) == 3:
            result = np.ones((target_h, target_w, image.shape[2]), dtype=image.dtype) * 255
            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2
            result[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
        else:
            result = np.ones((target_h, target_w), dtype=image.dtype) * 255
            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2
            result[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

        return result

    @staticmethod
    def enhance_contrast(image: np.ndarray) -> np.ndarray:
        """Enhance image contrast using CLAHE."""
        if len(image.shape) == 3:
            # Convert to LAB color space
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)

            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)

            # Merge and convert back
            lab = cv2.merge([l, a, b])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            return clahe.apply(image)

class MathUtils:
    """Utility class for mathematical operations."""

    @staticmethod
    def find_fibonacci_relationships(values: List[float], tolerance: float = 0.1) -> List[Dict[str, Any]]:
        """Find Fibonacci-like relationships in a sequence of values."""
        if len(values) < 3:
            return []

        golden_ratio = (1 + math.sqrt(5)) / 2
        relationships = []

        for i in range(len(values) - 2):
            for j in range(i + 1, len(values) - 1):
                for k in range(j + 1, len(values)):
                    v1, v2, v3 = values[i], values[j], values[k]

                    # Check if v3/v2 ≈ v2/v1 ≈ golden ratio
                    if v1 > 0 and v2 > 0:
                        ratio1 = v2 / v1
                        ratio2 = v3 / v2

                        if abs(ratio1 - golden_ratio) < tolerance and abs(ratio2 - golden_ratio) < tolerance:
                            relationships.append({
                                'indices': (i, j, k),
                                'values': (v1, v2, v3),
                                'ratios': (ratio1, ratio2),
                                'score': 1 - max(abs(ratio1 - golden_ratio), abs(ratio2 - golden_ratio)) / tolerance
                            })

        return relationships

    @staticmethod
    def detect_rotational_symmetry(points: List[Tuple[float, float]], 
                                 center: Tuple[float, float] = None) -> Dict[str, Any]:
        """Detect rotational symmetry in a set of points."""
        if len(points) < 3:
            return {'order': 1, 'score': 0.0}

        if center is None:
            center = (np.mean([p[0] for p in points]), np.mean([p[1] for p in points]))

        # Convert to polar coordinates relative to center
        polar_points = []
        for x, y in points:
            r = math.sqrt((x - center[0])**2 + (y - center[1])**2)
            theta = math.atan2(y - center[1], x - center[0])
            polar_points.append((r, theta))

        best_symmetry = {'order': 1, 'score': 0.0}

        # Test for different orders of symmetry (2, 3, 4, 6, 8)
        for order in [2, 3, 4, 6, 8]:
            angle_step = 2 * math.pi / order
            score = 0.0

            for r, theta in polar_points:
                # Find best matching point for each rotated position
                best_match = 0.0
                for i in range(1, order):
                    rotated_theta = (theta + i * angle_step) % (2 * math.pi)

                    # Find closest point with similar radius
                    closest_match = 0.0
                    for r2, theta2 in polar_points:
                        if abs(r - r2) < r * 0.1:  # Similar radius
                            angle_diff = min(abs(rotated_theta - theta2), 
                                           2 * math.pi - abs(rotated_theta - theta2))
                            if angle_diff < angle_step * 0.3:  # Close angle
                                match_score = 1 - (angle_diff / (angle_step * 0.3))
                                closest_match = max(closest_match, match_score)

                    best_match = max(best_match, closest_match)

                score += best_match

            avg_score = score / len(polar_points) if len(polar_points) > 0 else 0

            if avg_score > best_symmetry['score']:
                best_symmetry = {'order': order, 'score': avg_score}

        return best_symmetry

class VisualizationUtils:
    """Utility class for visualization operations."""

    @staticmethod
    def plot_pattern_analysis(image: np.ndarray, dots: List[Tuple[float, float]], 
                            contours: List[np.ndarray], symmetry_info: Dict[str, Any],
                            title: str = "Pattern Analysis") -> None:
        """Plot comprehensive pattern analysis visualization."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(title, fontsize=16)

        # Original image
        axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image, 
                         cmap='gray')
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')

        # Detected dots
        axes[0, 1].imshow(image, cmap='gray')
        if dots:
            dots_array = np.array(dots)
            axes[0, 1].scatter(dots_array[:, 0], dots_array[:, 1], c='red', s=30, alpha=0.8)
        axes[0, 1].set_title(f'Detected Dots ({len(dots)})')
        axes[0, 1].axis('off')

        # Contours
        contour_img = np.zeros_like(image)
        for i, contour in enumerate(contours):
            cv2.drawContours(contour_img, [contour], -1, (255), 2)
        axes[1, 0].imshow(contour_img, cmap='gray')
        axes[1, 0].set_title(f'Detected Contours ({len(contours)})')
        axes[1, 0].axis('off')

        # Symmetry visualization
        axes[1, 1].imshow(image, cmap='gray')
        if 'center' in symmetry_info:
            center = symmetry_info['center']
            axes[1, 1].plot(center[0], center[1], 'ro', markersize=8, label='Center')

            if symmetry_info.get('rotational_order', 1) > 1:
                # Draw rotational symmetry lines
                order = symmetry_info['rotational_order']
                for i in range(order):
                    angle = 2 * math.pi * i / order
                    x_end = center[0] + 100 * math.cos(angle)
                    y_end = center[1] + 100 * math.sin(angle)
                    axes[1, 1].plot([center[0], x_end], [center[1], y_end], 
                                   'b--', alpha=0.7)

        title_text = f"Symmetry Analysis\n"
        if 'rotational_order' in symmetry_info:
            title_text += f"Rotational: {symmetry_info['rotational_order']}-fold\n"
        if 'symmetry_lines' in symmetry_info:
            title_text += f"Reflection lines: {len(symmetry_info['symmetry_lines'])}"

        axes[1, 1].set_title(title_text)
        axes[1, 1].axis('off')
        axes[1, 1].legend()

        plt.tight_layout()
        plt.show()

    @staticmethod
    def save_pattern_comparison(original: np.ndarray, generated: np.ndarray, 
                              filename: str, metadata: Dict[str, Any] = None) -> None:
        """Save comparison visualization of original and generated patterns."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        # Original pattern
        axes[0].imshow(original, cmap='gray')
        axes[0].set_title('Original Pattern')
        axes[0].axis('off')

        # Generated pattern
        axes[1].imshow(generated, cmap='gray')
        axes[1].set_title('Generated Pattern')
        axes[1].axis('off')

        if metadata:
            info_text = "\n".join([f"{k}: {v}" for k, v in metadata.items()])
            fig.text(0.5, 0.02, info_text, ha='center', fontsize=10, 
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()

def cluster_points(points: List[Tuple[float, float]], eps: float = 10.0, 
                  min_samples: int = 2) -> List[List[Tuple[float, float]]]:
    """Cluster points using DBSCAN algorithm."""
    if len(points) < min_samples:
        return [points] if points else []

    points_array = np.array(points)
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(points_array)

    clusters = []
    for label in set(clustering.labels_):
        if label == -1:  # Noise points
            continue
        cluster_points = points_array[clustering.labels_ == label]
        clusters.append([tuple(point) for point in cluster_points])

    return clusters

def load_config(config_path: str = None) -> Dict[str, Any]:
    """Load configuration parameters."""
    default_config = {
        'image_processing': {
            'target_size': (512, 512),
            'gaussian_blur_kernel': 3,
            'threshold_value': 127,
            'morphology_kernel_size': 3
        },
        'dot_detection': {
            'hough_circles_dp': 1,
            'hough_circles_min_dist': 20,
            'hough_circles_param1': 50,
            'hough_circles_param2': 30,
            'hough_circles_min_radius': 5,
            'hough_circles_max_radius': 50
        },
        'pattern_analysis': {
            'contour_min_area': 100,
            'symmetry_tolerance': 0.1,
            'fibonacci_tolerance': 0.15
        },
        'generation': {
            'grid_spacing': 30,
            'curve_smoothness': 0.1,
            'line_thickness': 2
        }
    }

    if config_path and os.path.exists(config_path):
        import json
        with open(config_path, 'r') as f:
            user_config = json.load(f)
        # Merge configurations
        for section, params in user_config.items():
            if section in default_config:
                default_config[section].update(params)

    return default_config
