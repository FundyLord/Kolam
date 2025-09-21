"""
Rule extraction module for Kolam patterns.
Converts visual patterns to mathematical representations and extracts design principles.
"""

import numpy as np
import cv2
from typing import List, Tuple, Dict, Any, Optional
import networkx as nx
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN
import itertools
import math

from .utils import GeometricUtils, MathUtils, cluster_points, load_config

class KolamRuleExtractor:
    """Extract mathematical rules and design principles from Kolam patterns."""

    def __init__(self, config: Dict[str, Any] = None):
        """Initialize the rule extractor."""
        self.config = config or load_config()
        self.extracted_rules = {}
        self.pattern_graph = None
        self.grid_parameters = {}

    def extract_design_rules(self, image: np.ndarray, dots: List[Tuple[float, float]], 
                           contours: List[np.ndarray]) -> Dict[str, Any]:
        """Extract comprehensive design rules from a Kolam pattern."""
        rules = {
            'grid_rules': self._extract_grid_rules(dots),
            'connection_rules': self._extract_connection_rules(dots, contours),
            'symmetry_rules': self._extract_symmetry_rules(dots, contours),
            'geometric_rules': self._extract_geometric_rules(contours),
            'topological_rules': self._extract_topological_rules(dots, contours),
            'mathematical_patterns': self._extract_mathematical_patterns(dots),
        }

        # Create unified rule representation
        unified_rules = self._create_unified_rules(rules)

        self.extracted_rules = {
            'individual_rules': rules,
            'unified_rules': unified_rules,
            'confidence_scores': self._calculate_confidence_scores(rules),
            'generation_parameters': self._create_generation_parameters(rules)
        }

        return self.extracted_rules

    def _extract_grid_rules(self, dots: List[Tuple[float, float]]) -> Dict[str, Any]:
        """Extract rules related to grid structure and dot placement."""
        if len(dots) < 3:
            return {'type': 'insufficient_dots', 'parameters': {}}

        dots_array = np.array(dots)

        # Detect grid type and parameters
        grid_analysis = self._analyze_grid_structure(dots)

        # Calculate common spacings
        distances = []
        for i in range(len(dots)):
            for j in range(i + 1, len(dots)):
                dist = GeometricUtils.euclidean_distance(dots[i], dots[j])
                distances.append(dist)

        # Cluster distances to find grid spacings
        distance_clusters = self._cluster_distances(distances)

        # Determine grid orientation
        orientation = self._detect_grid_orientation(dots_array)

        grid_rules = {
            'type': grid_analysis.get('grid_type', 'irregular'),
            'parameters': {
                'primary_spacing': distance_clusters[0]['distance'] if distance_clusters else 0,
                'secondary_spacing': distance_clusters[1]['distance'] if len(distance_clusters) > 1 else 0,
                'orientation_angle': orientation,
                'regularity_score': grid_analysis.get('regularity_score', 0),
                'dot_count': len(dots),
                'bounding_dimensions': self._calculate_bounding_dimensions(dots),
                'center_point': self._calculate_centroid(dots)
            },
            'constraints': {
                'minimum_spacing': min(distances) if distances else 0,
                'maximum_spacing': max(distances) if distances else 0,
                'spacing_tolerance': np.std(distances) if distances else 0
            }
        }

        return grid_rules

    def _extract_connection_rules(self, dots: List[Tuple[float, float]], 
                                contours: List[np.ndarray]) -> Dict[str, Any]:
        """Extract rules about how elements connect in the pattern."""
        if not dots or not contours:
            return {'type': 'no_connections', 'parameters': {}}

        # Build connectivity graph
        connectivity_graph = self._build_connectivity_graph(dots, contours)

        # Analyze connection patterns
        connection_analysis = self._analyze_connections(connectivity_graph, dots)

        # Extract curve types between connections
        curve_types = self._classify_curve_types(contours)

        connection_rules = {
            'type': 'connected_pattern',
            'parameters': {
                'connectivity_degree': connection_analysis['avg_degree'],
                'connection_density': connection_analysis['density'],
                'path_complexity': connection_analysis['path_complexity'],
                'curve_distribution': curve_types,
                'dominant_connection_type': max(curve_types.keys(), key=curve_types.get) if curve_types else 'unknown'
            },
            'graph_properties': {
                'is_connected': nx.is_connected(connectivity_graph),
                'num_components': nx.number_connected_components(connectivity_graph),
                'has_eulerian_path': nx.is_eulerian(connectivity_graph),
                'clustering_coefficient': nx.average_clustering(connectivity_graph)
            }
        }

        return connection_rules

    def _extract_symmetry_rules(self, dots: List[Tuple[float, float]], 
                              contours: List[np.ndarray]) -> Dict[str, Any]:
        """Extract symmetry-related rules."""
        if len(dots) < 3:
            return {'type': 'no_symmetry', 'parameters': {}}

        # Analyze rotational symmetry
        center = self._calculate_centroid(dots)
        rotational_analysis = MathUtils.detect_rotational_symmetry(dots, center)

        # Analyze reflection symmetry
        reflection_lines = GeometricUtils.detect_symmetry_lines(dots)

        # Analyze translational symmetry (if applicable)
        translational_vectors = self._detect_translational_symmetry(dots)

        symmetry_rules = {
            'type': 'symmetric_pattern',
            'parameters': {
                'rotational_order': rotational_analysis['order'],
                'rotational_center': center,
                'rotational_score': rotational_analysis['score'],
                'reflection_lines': len(reflection_lines),
                'reflection_scores': [line['score'] for line in reflection_lines],
                'translational_vectors': translational_vectors,
                'dominant_symmetry': self._determine_dominant_symmetry(
                    rotational_analysis, reflection_lines, translational_vectors
                )
            },
            'constraints': {
                'preserve_rotational': rotational_analysis['score'] > 0.7,
                'preserve_reflection': len(reflection_lines) > 0 and 
                                     np.mean([line['score'] for line in reflection_lines]) > 0.7,
                'preserve_translation': len(translational_vectors) > 0
            }
        }

        return symmetry_rules

    def _extract_geometric_rules(self, contours: List[np.ndarray]) -> Dict[str, Any]:
        """Extract rules about geometric shapes and properties."""
        if not contours:
            return {'type': 'no_geometry', 'parameters': {}}

        geometric_properties = []

        for contour in contours:
            props = self._analyze_contour_geometry(contour)
            geometric_properties.append(props)

        # Aggregate geometric features
        shape_distribution = self._classify_shape_distribution(geometric_properties)
        complexity_metrics = self._calculate_geometric_complexity(geometric_properties)

        geometric_rules = {
            'type': 'geometric_pattern',
            'parameters': {
                'shape_distribution': shape_distribution,
                'complexity_score': complexity_metrics['overall_complexity'],
                'avg_circularity': np.mean([p['circularity'] for p in geometric_properties]),
                'avg_solidity': np.mean([p['solidity'] for p in geometric_properties]),
                'area_variation': np.std([p['area'] for p in geometric_properties]),
                'perimeter_variation': np.std([p['perimeter'] for p in geometric_properties])
            },
            'shape_constraints': {
                'min_area': min([p['area'] for p in geometric_properties]) if geometric_properties else 0,
                'max_area': max([p['area'] for p in geometric_properties]) if geometric_properties else 0,
                'preferred_shapes': [shape for shape, count in shape_distribution.items() 
                                   if count > len(contours) * 0.2]
            }
        }

        return geometric_rules

    def _extract_topological_rules(self, dots: List[Tuple[float, float]], 
                                 contours: List[np.ndarray]) -> Dict[str, Any]:
        """Extract topological rules (connectivity, loops, paths)."""
        if not dots and not contours:
            return {'type': 'no_topology', 'parameters': {}}

        # Build topological graph
        topo_graph = self._build_topological_graph(dots, contours)

        # Analyze topological properties
        topological_analysis = self._analyze_topological_properties(topo_graph)

        # Check for Kolam-specific topological constraints
        kolam_constraints = self._check_kolam_topological_constraints(topo_graph, dots)

        topological_rules = {
            'type': 'topological_pattern',
            'parameters': {
                'euler_characteristic': topological_analysis['euler_characteristic'],
                'genus': topological_analysis['genus'],
                'loop_count': topological_analysis['loop_count'],
                'branch_points': topological_analysis['branch_points'],
                'end_points': topological_analysis['end_points']
            },
            'kolam_constraints': {
                'closed_loops_only': kolam_constraints['closed_loops_only'],
                'single_continuous_path': kolam_constraints['single_continuous_path'],
                'all_dots_enclosed': kolam_constraints['all_dots_enclosed'],
                'no_loose_ends': kolam_constraints['no_loose_ends']
            }
        }

        return topological_rules

    def _extract_mathematical_patterns(self, dots: List[Tuple[float, float]]) -> Dict[str, Any]:
        """Extract mathematical sequences and patterns."""
        if len(dots) < 3:
            return {'type': 'insufficient_data', 'patterns': {}}

        # Extract distances for sequence analysis
        center = self._calculate_centroid(dots)
        distances_to_center = [
            GeometricUtils.euclidean_distance(dot, center) for dot in dots
        ]

        # Look for Fibonacci relationships
        fibonacci_patterns = MathUtils.find_fibonacci_relationships(distances_to_center)

        # Look for arithmetic and geometric progressions
        arithmetic_progressions = self._find_arithmetic_progressions(distances_to_center)
        geometric_progressions = self._find_geometric_progressions(distances_to_center)

        # Analyze angular relationships
        angles = self._calculate_angular_distribution(dots, center)
        angular_patterns = self._analyze_angular_patterns(angles)

        mathematical_rules = {
            'type': 'mathematical_pattern',
            'patterns': {
                'fibonacci': {
                    'found': len(fibonacci_patterns) > 0,
                    'relationships': fibonacci_patterns,
                    'strength': np.mean([p['score'] for p in fibonacci_patterns]) if fibonacci_patterns else 0
                },
                'arithmetic_progression': {
                    'found': len(arithmetic_progressions) > 0,
                    'sequences': arithmetic_progressions
                },
                'geometric_progression': {
                    'found': len(geometric_progressions) > 0,
                    'sequences': geometric_progressions
                },
                'angular_distribution': {
                    'type': angular_patterns['type'],
                    'regularity': angular_patterns['regularity'],
                    'dominant_angles': angular_patterns['dominant_angles']
                }
            }
        }

        return mathematical_rules

    def _create_unified_rules(self, rules: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Create a unified rule representation for pattern generation."""
        unified = {
            'pattern_type': self._determine_overall_pattern_type(rules),
            'complexity_level': self._calculate_overall_complexity(rules),
            'generation_strategy': self._determine_generation_strategy(rules),
            'key_parameters': {},
            'constraints': []
        }

        # Extract key parameters from each rule type
        for rule_type, rule_data in rules.items():
            if 'parameters' in rule_data:
                for param_name, param_value in rule_data['parameters'].items():
                    unified['key_parameters'][f"{rule_type}_{param_name}"] = param_value

        # Collect all constraints
        for rule_type, rule_data in rules.items():
            if 'constraints' in rule_data:
                for constraint_name, constraint_value in rule_data['constraints'].items():
                    unified['constraints'].append({
                        'type': constraint_name,
                        'value': constraint_value,
                        'source': rule_type
                    })

        return unified

    def _calculate_confidence_scores(self, rules: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
        """Calculate confidence scores for extracted rules."""
        confidence_scores = {}

        for rule_type, rule_data in rules.items():
            if rule_type == 'grid_rules':
                score = rule_data['parameters'].get('regularity_score', 0.0)
            elif rule_type == 'symmetry_rules':
                score = rule_data['parameters'].get('rotational_score', 0.0)
            elif rule_type == 'mathematical_patterns':
                fib_score = rule_data['patterns']['fibonacci'].get('strength', 0.0)
                ang_score = rule_data['patterns']['angular_distribution'].get('regularity', 0.0)
                score = (fib_score + ang_score) / 2
            else:
                score = 0.5  # Default moderate confidence

            confidence_scores[rule_type] = min(1.0, max(0.0, score))

        return confidence_scores

    def _create_generation_parameters(self, rules: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Create parameters suitable for pattern generation."""
        gen_params = {
            'grid_config': {},
            'drawing_config': {},
            'symmetry_config': {},
            'validation_config': {}
        }

        # Grid configuration
        if 'grid_rules' in rules:
            grid_params = rules['grid_rules']['parameters']
            gen_params['grid_config'] = {
                'spacing': grid_params.get('primary_spacing', 30),
                'secondary_spacing': grid_params.get('secondary_spacing', 0),
                'orientation': grid_params.get('orientation_angle', 0),
                'grid_type': rules['grid_rules'].get('type', 'square'),
                'dimensions': grid_params.get('bounding_dimensions', (200, 200))
            }

        # Drawing configuration  
        if 'connection_rules' in rules:
            conn_params = rules['connection_rules']['parameters']
            gen_params['drawing_config'] = {
                'curve_type': conn_params.get('dominant_connection_type', 'smooth'),
                'line_thickness': 2,
                'connection_density': conn_params.get('connection_density', 0.5)
            }

        # Symmetry configuration
        if 'symmetry_rules' in rules:
            sym_params = rules['symmetry_rules']['parameters']
            gen_params['symmetry_config'] = {
                'rotational_order': sym_params.get('rotational_order', 1),
                'reflection_lines': sym_params.get('reflection_lines', 0),
                'center': sym_params.get('rotational_center', (0, 0)),
                'preserve_symmetry': sym_params.get('dominant_symmetry', 'none') != 'none'
            }

        # Validation configuration
        if 'topological_rules' in rules:
            topo_constraints = rules['topological_rules']['kolam_constraints']
            gen_params['validation_config'] = {
                'require_closed_loops': topo_constraints.get('closed_loops_only', True),
                'require_continuous_path': topo_constraints.get('single_continuous_path', True),
                'require_dot_enclosure': topo_constraints.get('all_dots_enclosed', True),
                'forbid_loose_ends': topo_constraints.get('no_loose_ends', True)
            }

        return gen_params

    # Helper methods for rule extraction
    def _analyze_grid_structure(self, dots: List[Tuple[float, float]]) -> Dict[str, Any]:
        """Analyze the underlying grid structure."""
        if len(dots) < 4:
            return {'grid_type': 'insufficient_dots', 'regularity_score': 0.0}

        dots_array = np.array(dots)

        # Try to detect regular grid patterns
        # This is a simplified version - could be expanded with more sophisticated algorithms

        # Calculate distances between consecutive points (when sorted)
        center = np.mean(dots_array, axis=0)

        # Sort dots by angle from center
        angles = [np.arctan2(dot[1] - center[1], dot[0] - center[0]) for dot in dots]
        sorted_indices = np.argsort(angles)
        sorted_dots = dots_array[sorted_indices]

        # Check for regular angular spacing
        angle_diffs = np.diff(np.array(angles)[sorted_indices])
        angle_regularity = 1.0 - np.std(angle_diffs) / np.mean(angle_diffs) if np.mean(angle_diffs) > 0 else 0.0

        # Check for regular radial spacing
        distances_from_center = [np.linalg.norm(dot - center) for dot in sorted_dots]
        distance_regularity = 1.0 - np.std(distances_from_center) / np.mean(distances_from_center) if np.mean(distances_from_center) > 0 else 0.0

        overall_regularity = (angle_regularity + distance_regularity) / 2

        # Classify grid type based on regularity and arrangement
        if overall_regularity > 0.8:
            grid_type = 'regular_grid'
        elif overall_regularity > 0.5:
            grid_type = 'semi_regular_grid'
        else:
            grid_type = 'irregular_grid'

        return {
            'grid_type': grid_type,
            'regularity_score': overall_regularity,
            'angle_regularity': angle_regularity,
            'radial_regularity': distance_regularity
        }

    def _cluster_distances(self, distances: List[float], tolerance: float = 5.0) -> List[Dict[str, Any]]:
        """Cluster distances to find common spacings."""
        if len(distances) < 2:
            return []

        distances_array = np.array(distances).reshape(-1, 1)
        clustering = DBSCAN(eps=tolerance, min_samples=2).fit(distances_array)

        clusters = []
        for label in set(clustering.labels_):
            if label == -1:  # Skip noise
                continue

            cluster_distances = np.array(distances)[clustering.labels_ == label]
            clusters.append({
                'distance': float(np.mean(cluster_distances)),
                'std': float(np.std(cluster_distances)),
                'count': len(cluster_distances)
            })

        # Sort by frequency
        clusters.sort(key=lambda x: x['count'], reverse=True)
        return clusters

    def _detect_grid_orientation(self, dots_array: np.ndarray) -> float:
        """Detect the primary orientation of the grid."""
        if len(dots_array) < 2:
            return 0.0

        # Find the dominant direction by analyzing nearest neighbor vectors
        directions = []

        for i, dot in enumerate(dots_array):
            # Find nearest neighbors
            distances = [np.linalg.norm(dot - other_dot) for j, other_dot in enumerate(dots_array) if i != j]
            if distances:
                nearest_idx = np.argmin(distances)
                nearest_dot = dots_array[nearest_idx if nearest_idx < i else nearest_idx + 1]

                # Calculate direction vector
                direction = nearest_dot - dot
                angle = np.arctan2(direction[1], direction[0])
                directions.append(angle)

        if directions:
            # Find the most common direction (accounting for periodicity)
            directions = np.array(directions)
            # Normalize to [0, π) range (since directions are bidirectional)
            directions = directions % np.pi

            # Simple clustering to find dominant orientation
            hist, bin_edges = np.histogram(directions, bins=18, range=(0, np.pi))
            dominant_bin = np.argmax(hist)
            dominant_angle = (bin_edges[dominant_bin] + bin_edges[dominant_bin + 1]) / 2

            return float(dominant_angle)

        return 0.0

    def _calculate_bounding_dimensions(self, dots: List[Tuple[float, float]]) -> Tuple[float, float]:
        """Calculate bounding box dimensions."""
        if not dots:
            return (0.0, 0.0)

        x_coords = [p[0] for p in dots]
        y_coords = [p[1] for p in dots]

        width = max(x_coords) - min(x_coords)
        height = max(y_coords) - min(y_coords)

        return (width, height)

    def _calculate_centroid(self, points: List[Tuple[float, float]]) -> Tuple[float, float]:
        """Calculate centroid of points."""
        if not points:
            return (0.0, 0.0)

        x_center = sum(p[0] for p in points) / len(points)
        y_center = sum(p[1] for p in points) / len(points)

        return (x_center, y_center)

    def _build_connectivity_graph(self, dots: List[Tuple[float, float]], 
                                contours: List[np.ndarray]) -> nx.Graph:
        """Build a graph representing connectivity between elements."""
        G = nx.Graph()

        # Add dots as nodes
        for i, dot in enumerate(dots):
            G.add_node(i, pos=dot, type='dot')

        # Analyze contours to determine connections
        for contour in contours:
            # Find dots that are close to this contour
            connected_dots = []
            for i, dot in enumerate(dots):
                # Check if dot is near the contour
                dist = cv2.pointPolygonTest(contour, dot, True)
                if abs(dist) < 20:  # Within 20 pixels
                    connected_dots.append(i)

            # Connect all dots associated with this contour
            for i in range(len(connected_dots)):
                for j in range(i + 1, len(connected_dots)):
                    if not G.has_edge(connected_dots[i], connected_dots[j]):
                        G.add_edge(connected_dots[i], connected_dots[j], 
                                 weight=GeometricUtils.euclidean_distance(
                                     dots[connected_dots[i]], dots[connected_dots[j]]
                                 ))

        return G

    def _analyze_connections(self, graph: nx.Graph, dots: List[Tuple[float, float]]) -> Dict[str, Any]:
        """Analyze connection patterns in the graph."""
        if graph.number_of_nodes() == 0:
            return {'avg_degree': 0, 'density': 0, 'path_complexity': 0}

        # Calculate basic graph metrics
        degrees = [graph.degree(node) for node in graph.nodes()]
        avg_degree = np.mean(degrees) if degrees else 0
        density = nx.density(graph)

        # Calculate path complexity
        if graph.number_of_nodes() > 1:
            try:
                avg_path_length = nx.average_shortest_path_length(graph)
                path_complexity = avg_path_length / max(1, np.log(graph.number_of_nodes()))
            except nx.NetworkXError:
                path_complexity = 0
        else:
            path_complexity = 0

        return {
            'avg_degree': avg_degree,
            'density': density,
            'path_complexity': path_complexity,
            'degree_distribution': degrees
        }

    def _classify_curve_types(self, contours: List[np.ndarray]) -> Dict[str, int]:
        """Classify the types of curves in the contours."""
        curve_types = {'straight': 0, 'circular': 0, 'complex': 0, 'angular': 0}

        for contour in contours:
            if len(contour) < 5:
                continue

            # Analyze curve characteristics
            perimeter = cv2.arcLength(contour, True)
            area = cv2.contourArea(contour)

            if area > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)

                if circularity > 0.8:
                    curve_types['circular'] += 1
                elif circularity > 0.3:
                    curve_types['complex'] += 1
                else:
                    # Check for straight lines vs angular patterns
                    hull = cv2.convexHull(contour)
                    hull_area = cv2.contourArea(hull)
                    solidity = area / hull_area if hull_area > 0 else 0

                    if solidity > 0.9:
                        curve_types['straight'] += 1
                    else:
                        curve_types['angular'] += 1

        return curve_types

    # Additional helper methods would be implemented here...
    # For brevity, I'll include placeholders for the remaining methods

    def _detect_translational_symmetry(self, dots: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Detect translational symmetry vectors."""
        # Placeholder implementation
        return []

    def _determine_dominant_symmetry(self, rotational, reflection, translational) -> str:
        """Determine the dominant type of symmetry."""
        if rotational['score'] > 0.8:
            return f"rotational_{rotational['order']}"
        elif reflection and np.mean([line['score'] for line in reflection]) > 0.8:
            return "reflection"
        elif translational:
            return "translational"
        else:
            return "none"

    def _analyze_contour_geometry(self, contour: np.ndarray) -> Dict[str, float]:
        """Analyze geometric properties of a contour."""
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        # Calculate circularity
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0

        # Calculate solidity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0

        return {
            'area': float(area),
            'perimeter': float(perimeter),
            'circularity': float(circularity),
            'solidity': float(solidity)
        }

    def _classify_shape_distribution(self, geometric_properties: List[Dict[str, float]]) -> Dict[str, int]:
        """Classify distribution of shapes."""
        shape_counts = {'circular': 0, 'rectangular': 0, 'complex': 0}

        for props in geometric_properties:
            if props['circularity'] > 0.8:
                shape_counts['circular'] += 1
            elif props['solidity'] > 0.9:
                shape_counts['rectangular'] += 1
            else:
                shape_counts['complex'] += 1

        return shape_counts

    def _calculate_geometric_complexity(self, geometric_properties: List[Dict[str, float]]) -> Dict[str, float]:
        """Calculate geometric complexity metrics."""
        if not geometric_properties:
            return {'overall_complexity': 0.0}

        # Simple complexity metric based on variation in properties
        area_var = np.var([p['area'] for p in geometric_properties])
        circularity_var = np.var([p['circularity'] for p in geometric_properties])

        complexity = (area_var + circularity_var) / 2

        return {'overall_complexity': float(complexity)}

    def _build_topological_graph(self, dots: List[Tuple[float, float]], 
                               contours: List[np.ndarray]) -> nx.Graph:
        """Build topological representation."""
        # Simplified implementation - would be more sophisticated in practice
        return self._build_connectivity_graph(dots, contours)

    def _analyze_topological_properties(self, graph: nx.Graph) -> Dict[str, Any]:
        """Analyze topological properties."""
        return {
            'euler_characteristic': 0,  # Simplified
            'genus': 0,
            'loop_count': len(list(nx.simple_cycles(graph))),
            'branch_points': len([n for n in graph.nodes() if graph.degree(n) > 2]),
            'end_points': len([n for n in graph.nodes() if graph.degree(n) == 1])
        }

    def _check_kolam_topological_constraints(self, graph: nx.Graph, 
                                           dots: List[Tuple[float, float]]) -> Dict[str, bool]:
        """Check Kolam-specific topological constraints."""
        return {
            'closed_loops_only': len([n for n in graph.nodes() if graph.degree(n) == 1]) == 0,
            'single_continuous_path': nx.is_connected(graph),
            'all_dots_enclosed': True,  # Simplified check
            'no_loose_ends': len([n for n in graph.nodes() if graph.degree(n) == 1]) == 0
        }

    def _find_arithmetic_progressions(self, values: List[float]) -> List[Dict[str, Any]]:
        """Find arithmetic progressions in values."""
        # Simplified implementation
        return []

    def _find_geometric_progressions(self, values: List[float]) -> List[Dict[str, Any]]:
        """Find geometric progressions in values."""
        # Simplified implementation
        return []

    def _calculate_angular_distribution(self, dots: List[Tuple[float, float]], 
                                     center: Tuple[float, float]) -> List[float]:
        """Calculate angular distribution of dots around center."""
        angles = []
        for dot in dots:
            angle = np.arctan2(dot[1] - center[1], dot[0] - center[0])
            angles.append(angle)
        return angles

    def _analyze_angular_patterns(self, angles: List[float]) -> Dict[str, Any]:
        """Analyze patterns in angular distribution."""
        if len(angles) < 3:
            return {'type': 'insufficient_data', 'regularity': 0.0, 'dominant_angles': []}

        # Normalize angles to [0, 2π)
        normalized_angles = [(angle + 2*np.pi) % (2*np.pi) for angle in angles]
        normalized_angles.sort()

        # Calculate angular differences
        diffs = []
        for i in range(len(normalized_angles)):
            next_i = (i + 1) % len(normalized_angles)
            diff = (normalized_angles[next_i] - normalized_angles[i] + 2*np.pi) % (2*np.pi)
            diffs.append(diff)

        # Analyze regularity
        mean_diff = np.mean(diffs)
        std_diff = np.std(diffs)
        regularity = 1.0 - (std_diff / mean_diff) if mean_diff > 0 else 0.0

        # Determine pattern type
        if regularity > 0.9:
            pattern_type = 'regular'
        elif regularity > 0.6:
            pattern_type = 'semi_regular'
        else:
            pattern_type = 'irregular'

        return {
            'type': pattern_type,
            'regularity': regularity,
            'dominant_angles': normalized_angles[:5]  # Top 5 angles
        }

    def _determine_overall_pattern_type(self, rules: Dict[str, Dict[str, Any]]) -> str:
        """Determine overall pattern type from extracted rules."""
        # Simple heuristic - could be more sophisticated
        if 'symmetry_rules' in rules and rules['symmetry_rules']['parameters']['rotational_order'] > 2:
            return 'symmetric'
        elif 'grid_rules' in rules and rules['grid_rules']['parameters']['regularity_score'] > 0.7:
            return 'grid_based'
        else:
            return 'freeform'

    def _calculate_overall_complexity(self, rules: Dict[str, Dict[str, Any]]) -> float:
        """Calculate overall pattern complexity."""
        complexity_factors = []

        if 'grid_rules' in rules:
            complexity_factors.append(1.0 - rules['grid_rules']['parameters'].get('regularity_score', 0))

        if 'connection_rules' in rules:
            complexity_factors.append(rules['connection_rules']['parameters'].get('path_complexity', 0))

        return np.mean(complexity_factors) if complexity_factors else 0.5

    def _determine_generation_strategy(self, rules: Dict[str, Dict[str, Any]]) -> str:
        """Determine the best generation strategy based on extracted rules."""
        if 'grid_rules' in rules and rules['grid_rules']['parameters'].get('regularity_score', 0) > 0.8:
            return 'grid_based'
        elif 'symmetry_rules' in rules and rules['symmetry_rules']['parameters'].get('rotational_score', 0) > 0.8:
            return 'symmetry_based'
        else:
            return 'curve_based'
