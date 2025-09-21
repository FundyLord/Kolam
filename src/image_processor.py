"""
Image processing module for Kolam pattern analysis.
Handles image preprocessing, dot detection, contour extraction, and basic geometric analysis.
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage import morphology, measure
from sklearn.cluster import DBSCAN

from .utils import ImageUtils, GeometricUtils, cluster_points, load_config

class KolamImageProcessor:
    """Main class for processing Kolam images."""

    def __init__(self, config: Dict[str, Any] = None):
        """Initialize the image processor with configuration."""
        self.config = config or load_config()
        self.original_image = None
        self.processed_image = None
        self.binary_image = None
        self.dots = []
        self.contours = []
        self.grid_info = {}

    def load_image(self, image_path: str) -> np.ndarray:
        """Load and preprocess an image."""
        self.original_image = cv2.imread(image_path)
        if self.original_image is None:
            raise ValueError(f"Could not load image from {image_path}")

        # Resize to standard size
        target_size = tuple(self.config['image_processing']['target_size'])
        self.original_image = ImageUtils.resize_image(self.original_image, target_size)

        return self.original_image

    def preprocess_image(self, image: np.ndarray = None) -> np.ndarray:
        """Apply preprocessing pipeline to image."""
        if image is None:
            image = self.original_image

        if image is None:
            raise ValueError("No image loaded. Call load_image() first.")

        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Enhance contrast
        enhanced = ImageUtils.enhance_contrast(gray)

        # Apply Gaussian blur to reduce noise
        kernel_size = self.config['image_processing']['gaussian_blur_kernel']
        blurred = cv2.GaussianBlur(enhanced, (kernel_size, kernel_size), 0)

        # Apply binary thresholding
        threshold_value = self.config['image_processing']['threshold_value']
        _, binary = cv2.threshold(blurred, threshold_value, 255, cv2.THRESH_BINARY)

        # Morphological operations to clean up the image
        kernel_size = self.config['image_processing']['morphology_kernel_size']
        kernel = np.ones((kernel_size, kernel_size), np.uint8)

        # Remove small noise
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        # Fill small gaps
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)

        self.processed_image = blurred
        self.binary_image = cleaned

        return cleaned

    def detect_dots(self, image: np.ndarray = None) -> List[Tuple[float, float]]:
        """Detect dots (pulli) in the Kolam pattern using multiple methods."""
        if image is None:
            image = self.processed_image

        if image is None:
            raise ValueError("No processed image available. Call preprocess_image() first.")

        dots = []

        # Method 1: HoughCircles detection
        hough_dots = self._detect_dots_hough_circles(image)
        dots.extend(hough_dots)

        # Method 2: Blob detection for remaining dots
        blob_dots = self._detect_dots_blob_detection(image)
        dots.extend(blob_dots)

        # Method 3: Contour-based detection for irregular dots
        contour_dots = self._detect_dots_contours(image)
        dots.extend(contour_dots)

        # Remove duplicates and cluster nearby points
        if dots:
            dots = self._remove_duplicate_dots(dots)

        self.dots = dots
        return dots

    def _detect_dots_hough_circles(self, image: np.ndarray) -> List[Tuple[float, float]]:
        """Detect circular dots using HoughCircles."""
        config = self.config['dot_detection']

        circles = cv2.HoughCircles(
            image,
            cv2.HOUGH_GRADIENT,
            dp=config['hough_circles_dp'],
            minDist=config['hough_circles_min_dist'],
            param1=config['hough_circles_param1'],
            param2=config['hough_circles_param2'],
            minRadius=config['hough_circles_min_radius'],
            maxRadius=config['hough_circles_max_radius']
        )

        dots = []
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            for (x, y, r) in circles:
                dots.append((float(x), float(y)))

        return dots

    def _detect_dots_blob_detection(self, image: np.ndarray) -> List[Tuple[float, float]]:
        """Detect dots using blob detection."""
        # Set up blob detector parameters
        params = cv2.SimpleBlobDetector_Params()

        # Filter by area
        params.filterByArea = True
        params.minArea = 20
        params.maxArea = 500

        # Filter by circularity
        params.filterByCircularity = True
        params.minCircularity = 0.3

        # Filter by convexity
        params.filterByConvexity = True
        params.minConvexity = 0.5

        # Create detector
        detector = cv2.SimpleBlobDetector_create(params)

        # Detect blobs
        keypoints = detector.detect(255 - image)  # Invert image for blob detection

        dots = []
        for kp in keypoints:
            dots.append((float(kp.pt[0]), float(kp.pt[1])))

        return dots

    def _detect_dots_contours(self, image: np.ndarray) -> List[Tuple[float, float]]:
        """Detect dots using contour analysis."""
        # Find contours
        contours, _ = cv2.findContours(255 - image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        dots = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if 20 < area < 500:  # Filter by area
                # Calculate circularity
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    if circularity > 0.3:  # Reasonably circular
                        # Get centroid
                        M = cv2.moments(contour)
                        if M["m00"] != 0:
                            cx = int(M["m10"] / M["m00"])
                            cy = int(M["m01"] / M["m00"])
                            dots.append((float(cx), float(cy)))

        return dots

    def _remove_duplicate_dots(self, dots: List[Tuple[float, float]], 
                             min_distance: float = 15.0) -> List[Tuple[float, float]]:
        """Remove duplicate dots that are too close to each other."""
        if len(dots) < 2:
            return dots

        # Use clustering to merge nearby points
        clusters = cluster_points(dots, eps=min_distance, min_samples=1)

        # Take centroid of each cluster
        merged_dots = []
        for cluster in clusters:
            if cluster:
                centroid_x = sum(p[0] for p in cluster) / len(cluster)
                centroid_y = sum(p[1] for p in cluster) / len(cluster)
                merged_dots.append((centroid_x, centroid_y))

        return merged_dots

    def extract_contours(self, image: np.ndarray = None) -> List[np.ndarray]:
        """Extract line contours from the processed image."""
        if image is None:
            image = self.binary_image

        if image is None:
            raise ValueError("No binary image available. Call preprocess_image() first.")

        # Find contours
        contours, hierarchy = cv2.findContours(
            255 - image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # Filter contours by area and characteristics
        min_area = self.config['pattern_analysis']['contour_min_area']
        filtered_contours = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                # Additional filtering can be added here
                # (e.g., aspect ratio, solidity, etc.)
                filtered_contours.append(contour)

        self.contours = filtered_contours
        return filtered_contours

    def analyze_grid_structure(self, dots: List[Tuple[float, float]] = None) -> Dict[str, Any]:
        """Analyze the grid structure of detected dots."""
        if dots is None:
            dots = self.dots

        if len(dots) < 4:
            return {'grid_detected': False, 'reason': 'Insufficient dots'}

        dots_array = np.array(dots)

        # Find potential grid spacings by analyzing distances
        distances = []
        for i in range(len(dots)):
            for j in range(i + 1, len(dots)):
                dist = GeometricUtils.euclidean_distance(dots[i], dots[j])
                distances.append(dist)

        distances = np.array(distances)

        # Cluster distances to find common spacings
        distance_clusters = self._cluster_distances(distances)

        # Determine grid parameters
        grid_info = {
            'grid_detected': len(distance_clusters) >= 1,
            'dots_count': len(dots),
            'common_distances': distance_clusters,
            'bounding_box': self._calculate_bounding_box(dots),
            'center': self._calculate_centroid(dots),
        }

        # Detect grid orientation and regularity
        if len(dots) >= 6:
            regularity_info = self._analyze_grid_regularity(dots_array)
            grid_info.update(regularity_info)

        self.grid_info = grid_info
        return grid_info

    def _cluster_distances(self, distances: np.ndarray, tolerance: float = 5.0) -> List[Dict[str, Any]]:
        """Cluster distances to find common grid spacings."""
        if len(distances) < 2:
            return []

        # Use DBSCAN to cluster distances
        distances_reshaped = distances.reshape(-1, 1)
        clustering = DBSCAN(eps=tolerance, min_samples=2).fit(distances_reshaped)

        clusters = []
        for label in set(clustering.labels_):
            if label == -1:  # Skip noise
                continue

            cluster_distances = distances[clustering.labels_ == label]
            clusters.append({
                'distance': float(np.mean(cluster_distances)),
                'std': float(np.std(cluster_distances)),
                'count': len(cluster_distances),
                'min': float(np.min(cluster_distances)),
                'max': float(np.max(cluster_distances))
            })

        # Sort by frequency (count)
        clusters.sort(key=lambda x: x['count'], reverse=True)
        return clusters

    def _calculate_bounding_box(self, dots: List[Tuple[float, float]]) -> Dict[str, float]:
        """Calculate bounding box of dots."""
        if not dots:
            return {'x_min': 0, 'y_min': 0, 'x_max': 0, 'y_max': 0, 'width': 0, 'height': 0}

        x_coords = [p[0] for p in dots]
        y_coords = [p[1] for p in dots]

        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)

        return {
            'x_min': x_min,
            'y_min': y_min,
            'x_max': x_max,
            'y_max': y_max,
            'width': x_max - x_min,
            'height': y_max - y_min
        }

    def _calculate_centroid(self, dots: List[Tuple[float, float]]) -> Tuple[float, float]:
        """Calculate centroid of dots."""
        if not dots:
            return (0.0, 0.0)

        x_center = sum(p[0] for p in dots) / len(dots)
        y_center = sum(p[1] for p in dots) / len(dots)

        return (x_center, y_center)

    def _analyze_grid_regularity(self, dots_array: np.ndarray) -> Dict[str, Any]:
        """Analyze the regularity and structure of the dot grid."""
        # Calculate distances to nearest neighbors for each dot
        nearest_distances = []
        for i, dot in enumerate(dots_array):
            distances_to_others = [
                np.linalg.norm(dot - other_dot) 
                for j, other_dot in enumerate(dots_array) 
                if i != j
            ]
            if distances_to_others:
                nearest_distances.append(min(distances_to_others))

        regularity_score = 0.0
        if nearest_distances:
            # Calculate coefficient of variation for regularity
            mean_distance = np.mean(nearest_distances)
            std_distance = np.std(nearest_distances)
            cv = std_distance / mean_distance if mean_distance > 0 else 1.0
            regularity_score = max(0, 1 - cv)  # Higher score = more regular

        # Try to detect rectangular grid pattern
        grid_type = self._detect_grid_type(dots_array)

        return {
            'regularity_score': regularity_score,
            'mean_nearest_distance': float(np.mean(nearest_distances)) if nearest_distances else 0.0,
            'std_nearest_distance': float(np.std(nearest_distances)) if nearest_distances else 0.0,
            'grid_type': grid_type
        }

    def _detect_grid_type(self, dots_array: np.ndarray) -> str:
        """Attempt to classify the type of grid pattern."""
        if len(dots_array) < 4:
            return 'insufficient_data'

        # Simple heuristics for common grid types
        center = np.mean(dots_array, axis=0)

        # Calculate angles from center to each dot
        angles = []
        for dot in dots_array:
            angle = np.arctan2(dot[1] - center[1], dot[0] - center[0])
            angles.append(angle)

        angles = np.array(angles)
        angles = np.sort(angles % (2 * np.pi))

        # Check for common symmetries
        if len(angles) >= 4:
            # Look for 4-fold symmetry (square-like)
            angle_diffs = np.diff(np.concatenate([angles, [angles[0] + 2*np.pi]]))
            if np.all(np.abs(angle_diffs - np.pi/2) < 0.3):
                return 'square_grid'

            # Look for 6-fold symmetry (hexagonal-like)
            if len(angles) >= 6:
                expected_diff = np.pi / 3
                if np.all(np.abs(angle_diffs[:6] - expected_diff) < 0.3):
                    return 'hexagonal_grid'

        return 'irregular_grid'

    def get_analysis_summary(self) -> Dict[str, Any]:
        """Get comprehensive analysis summary."""
        return {
            'image_info': {
                'original_shape': self.original_image.shape if self.original_image is not None else None,
                'processed': self.processed_image is not None,
                'binary_created': self.binary_image is not None
            },
            'dots_info': {
                'count': len(self.dots),
                'positions': self.dots
            },
            'contours_info': {
                'count': len(self.contours),
                'total_area': sum(cv2.contourArea(c) for c in self.contours) if self.contours else 0
            },
            'grid_info': self.grid_info
        }

    def visualize_analysis(self, save_path: str = None) -> None:
        """Visualize the complete analysis."""
        if self.original_image is None:
            raise ValueError("No image loaded for visualization.")

        from .utils import VisualizationUtils

        # Create symmetry info for visualization
        symmetry_info = {}
        if self.dots:
            symmetry_info['center'] = self._calculate_centroid(self.dots)

        VisualizationUtils.plot_pattern_analysis(
            self.original_image,
            self.dots,
            self.contours,
            symmetry_info,
            title="Kolam Pattern Analysis"
        )

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
