"""
Pattern generation module for creating new Kolam designs.
Implements multiple generation algorithms based on extracted rules and mathematical principles.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import List, Tuple, Dict, Any, Optional
import math
import turtle
import io
from PIL import Image, ImageDraw
import tempfile
import os

from .utils import GeometricUtils, load_config

class KolamPatternGenerator:
    """Generate new Kolam patterns based on extracted design rules."""

    def __init__(self, config: Dict[str, Any] = None):
        """Initialize the pattern generator."""
        self.config = config or load_config()
        self.canvas_size = (512, 512)
        self.generated_pattern = None
        self.generation_metadata = {}

    def generate_pattern(self, rules: Dict[str, Any], 
                        generation_method: str = 'auto') -> np.ndarray:
        """Generate a new Kolam pattern based on extracted rules."""

        # Determine generation method if auto
        if generation_method == 'auto':
            generation_method = rules.get('unified_rules', {}).get('generation_strategy', 'grid_based')

        # Get generation parameters
        gen_params = rules.get('generation_parameters', {})

        # Generate pattern based on method
        if generation_method == 'grid_based':
            pattern = self._generate_grid_based_pattern(gen_params)
        elif generation_method == 'symmetry_based':
            pattern = self._generate_symmetry_based_pattern(gen_params)
        elif generation_method == 'curve_based':
            pattern = self._generate_curve_based_pattern(gen_params)
        elif generation_method == 'turtle_graphics':
            pattern = self._generate_turtle_pattern(gen_params)
        elif generation_method == 'mathematical':
            pattern = self._generate_mathematical_pattern(gen_params)
        else:
            raise ValueError(f"Unknown generation method: {generation_method}")

        self.generated_pattern = pattern
        self.generation_metadata = {
            'method': generation_method,
            'parameters': gen_params,
            'canvas_size': self.canvas_size
        }

        return pattern

    def _generate_grid_based_pattern(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate pattern based on grid structure and dot placement."""
        grid_config = params.get('grid_config', {})
        drawing_config = params.get('drawing_config', {})

        # Set up canvas
        canvas = np.ones((*self.canvas_size, 3), dtype=np.uint8) * 255

        # Grid parameters
        spacing = grid_config.get('spacing', 40)
        grid_type = grid_config.get('grid_type', 'square')
        dimensions = grid_config.get('dimensions', self.canvas_size)

        # Calculate grid bounds
        center_x, center_y = self.canvas_size[0] // 2, self.canvas_size[1] // 2
        grid_width = min(dimensions[0], self.canvas_size[0] - 40)
        grid_height = min(dimensions[1], self.canvas_size[1] - 40)

        # Generate dot positions
        dots = self._generate_dot_grid(center_x, center_y, grid_width, grid_height, 
                                     spacing, grid_type)

        # Draw dots
        dot_radius = max(2, spacing // 10)
        for x, y in dots:
            cv2.circle(canvas, (int(x), int(y)), dot_radius, (100, 100, 100), -1)

        # Generate and draw connecting curves
        connections = self._generate_grid_connections(dots, spacing, drawing_config)

        for connection in connections:
            self._draw_curve_connection(canvas, connection, drawing_config)

        return canvas

    def _generate_symmetry_based_pattern(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate pattern based on symmetry principles."""
        symmetry_config = params.get('symmetry_config', {})
        drawing_config = params.get('drawing_config', {})

        canvas = np.ones((*self.canvas_size, 3), dtype=np.uint8) * 255

        # Symmetry parameters
        rotational_order = symmetry_config.get('rotational_order', 4)
        center = symmetry_config.get('center', (self.canvas_size[0]//2, self.canvas_size[1]//2))

        # Generate base pattern elements
        base_elements = self._generate_base_symmetry_elements(center, rotational_order)

        # Apply rotational symmetry
        all_elements = []
        for i in range(rotational_order):
            angle = 2 * np.pi * i / rotational_order
            rotated_elements = self._rotate_elements(base_elements, center, angle)
            all_elements.extend(rotated_elements)

        # Draw all elements
        for element in all_elements:
            self._draw_pattern_element(canvas, element, drawing_config)

        return canvas

    def _generate_curve_based_pattern(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate pattern based on curve analysis."""
        drawing_config = params.get('drawing_config', {})

        canvas = np.ones((*self.canvas_size, 3), dtype=np.uint8) * 255

        # Generate a flowing curve-based pattern
        curve_type = drawing_config.get('curve_type', 'smooth')
        num_curves = drawing_config.get('num_curves', 5)

        for i in range(num_curves):
            curve_points = self._generate_flowing_curve(self.canvas_size, curve_type, i)
            self._draw_smooth_curve(canvas, curve_points, drawing_config)

        return canvas

    def _generate_turtle_pattern(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate pattern using turtle graphics approach."""
        drawing_config = params.get('drawing_config', {})
        grid_config = params.get('grid_config', {})

        # Use PIL for turtle-like drawing
        img = Image.new('RGB', self.canvas_size, 'white')
        draw = ImageDraw.Draw(img)

        # Simulate turtle graphics
        turtle_state = {
            'x': self.canvas_size[0] // 2,
            'y': self.canvas_size[1] // 2,
            'angle': 0,
            'pen_down': True
        }

        # Generate turtle commands based on pattern rules
        commands = self._generate_turtle_commands(params)

        # Execute turtle commands
        for command in commands:
            self._execute_turtle_command(draw, turtle_state, command, drawing_config)

        # Convert PIL image to numpy array
        canvas = np.array(img)

        return canvas

    def _generate_mathematical_pattern(self, params: Dict[str, Any]) -> np.ndarray:
        """Generate pattern based on mathematical relationships."""
        canvas = np.ones((*self.canvas_size, 3), dtype=np.uint8) * 255

        center = (self.canvas_size[0] // 2, self.canvas_size[1] // 2)

        # Generate pattern based on mathematical sequences
        self._draw_fibonacci_spiral(canvas, center)
        self._draw_golden_ratio_rectangles(canvas, center)

        return canvas

    def _generate_dot_grid(self, center_x: float, center_y: float, 
                          width: float, height: float, spacing: float, 
                          grid_type: str) -> List[Tuple[float, float]]:
        """Generate dot positions based on grid parameters."""
        dots = []

        if grid_type == 'square':
            # Square grid
            cols = int(width // spacing) + 1
            rows = int(height // spacing) + 1

            start_x = center_x - (cols - 1) * spacing / 2
            start_y = center_y - (rows - 1) * spacing / 2

            for row in range(rows):
                for col in range(cols):
                    x = start_x + col * spacing
                    y = start_y + row * spacing
                    dots.append((x, y))

        elif grid_type == 'hexagonal':
            # Hexagonal grid
            hex_height = spacing * np.sqrt(3) / 2
            rows = int(height // hex_height) + 1

            for row in range(rows):
                y = center_y - height / 2 + row * hex_height

                # Alternate row offset for hexagonal pattern
                x_offset = (spacing / 2) if row % 2 == 1 else 0
                cols = int((width - x_offset) // spacing) + 1

                for col in range(cols):
                    x = center_x - width / 2 + x_offset + col * spacing
                    if abs(x - center_x) <= width / 2 and abs(y - center_y) <= height / 2:
                        dots.append((x, y))

        elif grid_type == 'triangular':
            # Triangular grid
            tri_height = spacing * np.sqrt(3) / 2
            rows = int(height // tri_height) + 1

            for row in range(rows):
                y = center_y - height / 2 + row * tri_height
                cols = int(width // spacing) + 1 - row % 2

                start_x = center_x - (cols - 1) * spacing / 2
                if row % 2 == 1:
                    start_x += spacing / 2

                for col in range(cols):
                    x = start_x + col * spacing
                    if abs(x - center_x) <= width / 2:
                        dots.append((x, y))

        return dots

    def _generate_grid_connections(self, dots: List[Tuple[float, float]], 
                                 spacing: float, drawing_config: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate connections between grid dots."""
        connections = []
        curve_type = drawing_config.get('curve_type', 'smooth')

        # Create connections based on proximity and pattern rules
        for i, dot1 in enumerate(dots):
            for j, dot2 in enumerate(dots[i+1:], i+1):
                distance = GeometricUtils.euclidean_distance(dot1, dot2)

                # Connect dots within reasonable distance
                if distance <= spacing * 1.5:
                    connection = {
                        'start': dot1,
                        'end': dot2,
                        'type': curve_type,
                        'control_points': self._generate_control_points(dot1, dot2, curve_type)
                    }
                    connections.append(connection)

        return connections

    def _generate_control_points(self, start: Tuple[float, float], 
                               end: Tuple[float, float], curve_type: str) -> List[Tuple[float, float]]:
        """Generate control points for curve connections."""
        if curve_type == 'straight':
            return []

        mid_x = (start[0] + end[0]) / 2
        mid_y = (start[1] + end[1]) / 2

        # Calculate perpendicular offset for curved connections
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.sqrt(dx*dx + dy*dy)

        if length == 0:
            return []

        # Perpendicular direction
        perp_x = -dy / length
        perp_y = dx / length

        # Curve intensity based on type
        if curve_type == 'smooth':
            offset = length * 0.2
        elif curve_type == 'dramatic':
            offset = length * 0.4
        else:
            offset = length * 0.1

        control_point = (mid_x + perp_x * offset, mid_y + perp_y * offset)
        return [control_point]

    def _draw_curve_connection(self, canvas: np.ndarray, connection: Dict[str, Any], 
                             drawing_config: Dict[str, Any]) -> None:
        """Draw a curve connection on the canvas."""
        start = connection['start']
        end = connection['end']
        control_points = connection.get('control_points', [])

        line_thickness = drawing_config.get('line_thickness', 2)
        color = (0, 0, 0)  # Black

        if not control_points:
            # Straight line
            cv2.line(canvas, (int(start[0]), int(start[1])), 
                    (int(end[0]), int(end[1])), color, line_thickness)
        else:
            # Bezier curve
            points = self._calculate_bezier_curve(start, control_points[0], end, num_points=50)

            for i in range(len(points) - 1):
                pt1 = (int(points[i][0]), int(points[i][1]))
                pt2 = (int(points[i+1][0]), int(points[i+1][1]))
                cv2.line(canvas, pt1, pt2, color, line_thickness)

    def _calculate_bezier_curve(self, start: Tuple[float, float], 
                              control: Tuple[float, float], end: Tuple[float, float], 
                              num_points: int = 50) -> List[Tuple[float, float]]:
        """Calculate points along a quadratic Bezier curve."""
        points = []

        for i in range(num_points + 1):
            t = i / num_points

            # Quadratic Bezier formula
            x = (1-t)**2 * start[0] + 2*(1-t)*t * control[0] + t**2 * end[0]
            y = (1-t)**2 * start[1] + 2*(1-t)*t * control[1] + t**2 * end[1]

            points.append((x, y))

        return points

    def _generate_base_symmetry_elements(self, center: Tuple[float, float], 
                                       order: int) -> List[Dict[str, Any]]:
        """Generate base elements for symmetrical pattern."""
        elements = []

        # Create basic shapes in one sector
        sector_angle = 2 * np.pi / order
        max_radius = min(self.canvas_size) // 3

        # Add concentric elements at different radii
        for radius in range(max_radius // 4, max_radius, max_radius // 4):
            # Create points along an arc in the first sector
            for angle_fraction in [0.2, 0.5, 0.8]:
                angle = sector_angle * angle_fraction
                x = center[0] + radius * np.cos(angle)
                y = center[1] + radius * np.sin(angle)

                elements.append({
                    'type': 'circle',
                    'center': (x, y),
                    'radius': 5,
                    'properties': {'fill': True}
                })

        # Add connecting curves
        if len(elements) >= 2:
            for i in range(0, len(elements)-1, 2):
                elements.append({
                    'type': 'curve',
                    'start': elements[i]['center'],
                    'end': elements[i+1]['center'],
                    'properties': {'thickness': 2}
                })

        return elements

    def _rotate_elements(self, elements: List[Dict[str, Any]], 
                        center: Tuple[float, float], angle: float) -> List[Dict[str, Any]]:
        """Rotate pattern elements around a center point."""
        rotated_elements = []

        cos_a = np.cos(angle)
        sin_a = np.sin(angle)

        for element in elements:
            new_element = element.copy()

            if element['type'] == 'circle':
                # Rotate center point
                old_center = element['center']
                dx = old_center[0] - center[0]
                dy = old_center[1] - center[1]

                new_x = center[0] + dx * cos_a - dy * sin_a
                new_y = center[1] + dx * sin_a + dy * cos_a

                new_element['center'] = (new_x, new_y)

            elif element['type'] == 'curve':
                # Rotate start and end points
                start = element['start']
                end = element['end']

                # Rotate start
                dx = start[0] - center[0]
                dy = start[1] - center[1]
                new_start_x = center[0] + dx * cos_a - dy * sin_a
                new_start_y = center[1] + dx * sin_a + dy * cos_a

                # Rotate end
                dx = end[0] - center[0]
                dy = end[1] - center[1]
                new_end_x = center[0] + dx * cos_a - dy * sin_a
                new_end_y = center[1] + dx * sin_a + dy * cos_a

                new_element['start'] = (new_start_x, new_start_y)
                new_element['end'] = (new_end_x, new_end_y)

            rotated_elements.append(new_element)

        return rotated_elements

    def _draw_pattern_element(self, canvas: np.ndarray, element: Dict[str, Any], 
                            drawing_config: Dict[str, Any]) -> None:
        """Draw a pattern element on the canvas."""
        if element['type'] == 'circle':
            center = element['center']
            radius = element['radius']
            properties = element.get('properties', {})

            color = (0, 0, 0)
            thickness = -1 if properties.get('fill', False) else 2

            cv2.circle(canvas, (int(center[0]), int(center[1])), 
                      int(radius), color, thickness)

        elif element['type'] == 'curve':
            start = element['start']
            end = element['end']
            properties = element.get('properties', {})

            thickness = properties.get('thickness', 2)
            color = (0, 0, 0)

            cv2.line(canvas, (int(start[0]), int(start[1])), 
                    (int(end[0]), int(end[1])), color, thickness)

    def _generate_flowing_curve(self, canvas_size: Tuple[int, int], 
                              curve_type: str, curve_index: int) -> List[Tuple[float, float]]:
        """Generate a flowing curve across the canvas."""
        points = []

        # Create a sinusoidal curve with variations
        num_points = 100
        amplitude = canvas_size[1] // 8
        frequency = 2 + curve_index * 0.5

        for i in range(num_points):
            t = i / (num_points - 1)
            x = t * canvas_size[0]

            if curve_type == 'smooth':
                y = canvas_size[1] // 2 + amplitude * np.sin(frequency * 2 * np.pi * t)
            elif curve_type == 'complex':
                y = (canvas_size[1] // 2 + 
                     amplitude * np.sin(frequency * 2 * np.pi * t) +
                     amplitude * 0.3 * np.sin(frequency * 4 * np.pi * t))
            else:
                y = canvas_size[1] // 2 + amplitude * np.sin(frequency * 2 * np.pi * t)

            # Add some offset for different curves
            y += curve_index * (canvas_size[1] // 10) - canvas_size[1] // 4

            points.append((x, y))

        return points

    def _draw_smooth_curve(self, canvas: np.ndarray, points: List[Tuple[float, float]], 
                          drawing_config: Dict[str, Any]) -> None:
        """Draw a smooth curve through the given points."""
        if len(points) < 2:
            return

        thickness = drawing_config.get('line_thickness', 2)
        color = (0, 0, 0)

        for i in range(len(points) - 1):
            pt1 = (int(points[i][0]), int(points[i][1]))
            pt2 = (int(points[i+1][0]), int(points[i+1][1]))

            # Ensure points are within canvas bounds
            if (0 <= pt1[0] < canvas.shape[1] and 0 <= pt1[1] < canvas.shape[0] and
                0 <= pt2[0] < canvas.shape[1] and 0 <= pt2[1] < canvas.shape[0]):
                cv2.line(canvas, pt1, pt2, color, thickness)

    def _generate_turtle_commands(self, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate turtle graphics commands for pattern creation."""
        commands = []

        # Simple example: create a geometric pattern
        grid_config = params.get('grid_config', {})
        spacing = grid_config.get('spacing', 40)

        # Create a pattern of connected shapes
        for i in range(4):
            commands.extend([
                {'type': 'forward', 'distance': spacing},
                {'type': 'right', 'angle': 90},
                {'type': 'forward', 'distance': spacing},
                {'type': 'left', 'angle': 45},
                {'type': 'forward', 'distance': spacing * 0.7},
                {'type': 'left', 'angle': 90},
                {'type': 'forward', 'distance': spacing * 0.7},
                {'type': 'right', 'angle': 135},
            ])

        return commands

    def _execute_turtle_command(self, draw: ImageDraw.Draw, turtle_state: Dict[str, Any], 
                              command: Dict[str, Any], drawing_config: Dict[str, Any]) -> None:
        """Execute a turtle graphics command."""
        if command['type'] == 'forward':
            distance = command['distance']
            angle_rad = math.radians(turtle_state['angle'])

            new_x = turtle_state['x'] + distance * math.cos(angle_rad)
            new_y = turtle_state['y'] + distance * math.sin(angle_rad)

            if turtle_state['pen_down']:
                thickness = drawing_config.get('line_thickness', 2)
                draw.line([(turtle_state['x'], turtle_state['y']), (new_x, new_y)], 
                         fill='black', width=thickness)

            turtle_state['x'] = new_x
            turtle_state['y'] = new_y

        elif command['type'] == 'right':
            turtle_state['angle'] += command['angle']

        elif command['type'] == 'left':
            turtle_state['angle'] -= command['angle']

        elif command['type'] == 'pen_up':
            turtle_state['pen_down'] = False

        elif command['type'] == 'pen_down':
            turtle_state['pen_down'] = True

    def _draw_fibonacci_spiral(self, canvas: np.ndarray, center: Tuple[float, float]) -> None:
        """Draw a Fibonacci spiral pattern."""
        # Fibonacci sequence for spiral
        fib = [1, 1, 2, 3, 5, 8, 13, 21]

        angle = 0
        scale = 3

        for i, f in enumerate(fib):
            radius = f * scale

            # Draw quarter circle arc
            start_angle = angle
            end_angle = angle + 90

            # Calculate arc points
            arc_points = []
            for a in range(int(start_angle), int(end_angle), 2):
                x = center[0] + radius * np.cos(np.radians(a))
                y = center[1] + radius * np.sin(np.radians(a))
                arc_points.append((int(x), int(y)))

            # Draw the arc
            for j in range(len(arc_points) - 1):
                cv2.line(canvas, arc_points[j], arc_points[j+1], (0, 0, 0), 2)

            angle += 90

    def _draw_golden_ratio_rectangles(self, canvas: np.ndarray, center: Tuple[float, float]) -> None:
        """Draw golden ratio rectangles."""
        golden_ratio = (1 + math.sqrt(5)) / 2

        # Start with a small square
        size = 20
        x, y = center[0] - size//2, center[1] - size//2

        for i in range(6):
            # Draw rectangle
            width = int(size)
            height = int(size / golden_ratio)

            cv2.rectangle(canvas, (int(x), int(y)), 
                         (int(x + width), int(y + height)), (0, 0, 0), 2)

            # Update for next rectangle
            size *= golden_ratio
            x -= width // 4
            y -= height // 4

    def create_pattern_variations(self, base_rules: Dict[str, Any], 
                                num_variations: int = 5) -> List[np.ndarray]:
        """Create multiple variations of a pattern."""
        variations = []

        for i in range(num_variations):
            # Modify parameters slightly for each variation
            modified_rules = self._create_parameter_variation(base_rules, variation_factor=0.1 * i)

            # Generate pattern with modified rules
            pattern = self.generate_pattern(modified_rules)
            variations.append(pattern)

        return variations

    def _create_parameter_variation(self, rules: Dict[str, Any], variation_factor: float = 0.1) -> Dict[str, Any]:
        """Create a variation of the rules with slight parameter modifications."""
        modified_rules = {}

        # Deep copy rules
        for key, value in rules.items():
            if isinstance(value, dict):
                modified_rules[key] = {}
                for subkey, subvalue in value.items():
                    if isinstance(subvalue, dict):
                        modified_rules[key][subkey] = {}
                        for subsubkey, subsubvalue in subvalue.items():
                            modified_rules[key][subkey][subsubkey] = subsubvalue
                    else:
                        modified_rules[key][subkey] = subvalue
            else:
                modified_rules[key] = value

        # Apply variations to numerical parameters
        if 'generation_parameters' in modified_rules:
            gen_params = modified_rules['generation_parameters']

            # Vary grid spacing
            if 'grid_config' in gen_params and 'spacing' in gen_params['grid_config']:
                original_spacing = gen_params['grid_config']['spacing']
                variation = original_spacing * variation_factor * np.random.uniform(-1, 1)
                gen_params['grid_config']['spacing'] = max(20, original_spacing + variation)

            # Vary line thickness
            if 'drawing_config' in gen_params and 'line_thickness' in gen_params['drawing_config']:
                original_thickness = gen_params['drawing_config']['line_thickness']
                variation = max(1, original_thickness + np.random.randint(-1, 2))
                gen_params['drawing_config']['line_thickness'] = variation

        return modified_rules

    def save_pattern(self, pattern: np.ndarray, filepath: str, 
                    metadata: Dict[str, Any] = None) -> None:
        """Save generated pattern to file."""
        # Save image
        cv2.imwrite(filepath, pattern)

        # Save metadata if provided
        if metadata:
            metadata_path = filepath.replace('.png', '_metadata.json').replace('.jpg', '_metadata.json')
            import json
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)

    def visualize_generation_process(self, rules: Dict[str, Any]) -> None:
        """Visualize the pattern generation process step by step."""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        generation_methods = ['grid_based', 'symmetry_based', 'curve_based', 
                            'turtle_graphics', 'mathematical']

        for i, method in enumerate(generation_methods):
            if i < len(axes):
                try:
                    pattern = self.generate_pattern(rules, method)
                    axes[i].imshow(pattern)
                    axes[i].set_title(f'{method.replace("_", " ").title()}')
                    axes[i].axis('off')
                except Exception as e:
                    axes[i].text(0.5, 0.5, f'Error: {str(e)[:50]}...', 
                               ha='center', va='center', transform=axes[i].transAxes)
                    axes[i].set_title(f'{method.replace("_", " ").title()}')
                    axes[i].axis('off')

        # Hide unused subplot
        if len(axes) > len(generation_methods):
            axes[-1].axis('off')

        plt.tight_layout()
        plt.suptitle('Kolam Pattern Generation Methods', fontsize=16, y=1.02)
        plt.show()

def create_sample_kolam_patterns() -> List[np.ndarray]:
    """Create sample Kolam patterns for demonstration."""
    generator = KolamPatternGenerator()
    patterns = []

    # Sample rules for different pattern types
    sample_rules = [
        {  # Grid-based pattern
            'generation_parameters': {
                'grid_config': {'spacing': 40, 'grid_type': 'square'},
                'drawing_config': {'curve_type': 'smooth', 'line_thickness': 2}
            }
        },
        {  # Symmetry-based pattern
            'generation_parameters': {
                'symmetry_config': {'rotational_order': 6, 'center': (256, 256)},
                'drawing_config': {'line_thickness': 2}
            }
        },
        {  # Mathematical pattern
            'generation_parameters': {
                'drawing_config': {'line_thickness': 2}
            }
        }
    ]

    methods = ['grid_based', 'symmetry_based', 'mathematical']

    for rules, method in zip(sample_rules, methods):
        pattern = generator.generate_pattern(rules, method)
        patterns.append(pattern)

    return patterns
