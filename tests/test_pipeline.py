#!/usr/bin/env python3
"""
Basic pipeline tests for Kolam Pattern Analyzer.
Tests the integration and functionality of all components.
"""

import sys
import os
import numpy as np
import cv2
import unittest
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.image_processor import KolamImageProcessor
from src.pattern_recognizer import GeometricFeatureExtractor
from src.rule_extractor import KolamRuleExtractor
from src.pattern_generator import KolamPatternGenerator, create_sample_kolam_patterns
from src.validator import KolamValidator
from src.utils import load_config

class TestKolamPipeline(unittest.TestCase):
    """Test suite for the complete Kolam analysis pipeline."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = load_config()

        # Initialize components
        self.image_processor = KolamImageProcessor(self.config)
        self.feature_extractor = GeometricFeatureExtractor()
        self.rule_extractor = KolamRuleExtractor(self.config)
        self.pattern_generator = KolamPatternGenerator(self.config)
        self.validator = KolamValidator(self.config)

        # Create test image
        self.test_image = self._create_test_image()

    def _create_test_image(self) -> np.ndarray:
        """Create a simple test Kolam image."""
        img = np.ones((256, 256, 3), dtype=np.uint8) * 255

        # Draw test pattern: dots in a grid
        for x in range(50, 200, 50):
            for y in range(50, 200, 50):
                cv2.circle(img, (x, y), 3, (100, 100, 100), -1)

        # Draw connecting lines
        cv2.line(img, (50, 50), (150, 50), (0, 0, 0), 2)
        cv2.line(img, (150, 50), (150, 150), (0, 0, 0), 2)
        cv2.line(img, (150, 150), (50, 150), (0, 0, 0), 2)
        cv2.line(img, (50, 150), (50, 50), (0, 0, 0), 2)

        return img

    def test_image_processor_initialization(self):
        """Test image processor initialization."""
        self.assertIsNotNone(self.image_processor)
        self.assertIsNotNone(self.image_processor.config)

    def test_image_preprocessing(self):
        """Test image preprocessing pipeline."""
        # Set original image
        self.image_processor.original_image = self.test_image

        # Test preprocessing
        processed = self.image_processor.preprocess_image()

        self.assertIsNotNone(processed)
        self.assertEqual(len(processed.shape), 2)  # Should be grayscale
        self.assertEqual(processed.dtype, np.uint8)

    def test_dot_detection(self):
        """Test dot detection functionality."""
        self.image_processor.original_image = self.test_image
        processed = self.image_processor.preprocess_image()

        dots = self.image_processor.detect_dots()

        self.assertIsInstance(dots, list)
        # Should detect some dots (at least 1)
        self.assertGreater(len(dots), 0)

        # Check dot format
        if dots:
            self.assertIsInstance(dots[0], tuple)
            self.assertEqual(len(dots[0]), 2)

    def test_contour_extraction(self):
        """Test contour extraction."""
        self.image_processor.original_image = self.test_image
        processed = self.image_processor.preprocess_image()

        contours = self.image_processor.extract_contours()

        self.assertIsInstance(contours, list)
        # Should find some contours
        self.assertGreater(len(contours), 0)

    def test_feature_extraction(self):
        """Test geometric feature extraction."""
        self.image_processor.original_image = self.test_image
        processed = self.image_processor.preprocess_image()
        dots = self.image_processor.detect_dots()
        contours = self.image_processor.extract_contours()

        features = self.feature_extractor.extract_features(
            self.test_image, dots, contours
        )

        self.assertIsInstance(features, dict)
        self.assertIn('dot_count', features)
        self.assertIn('contour_count', features)
        self.assertGreater(features['dot_count'], 0)

    def test_rule_extraction(self):
        """Test rule extraction from patterns."""
        self.image_processor.original_image = self.test_image
        processed = self.image_processor.preprocess_image()
        dots = self.image_processor.detect_dots()
        contours = self.image_processor.extract_contours()

        rules = self.rule_extractor.extract_design_rules(
            self.test_image, dots, contours
        )

        self.assertIsInstance(rules, dict)
        self.assertIn('individual_rules', rules)
        self.assertIn('unified_rules', rules)
        self.assertIn('generation_parameters', rules)

        # Check unified rules structure
        unified = rules['unified_rules']
        self.assertIn('pattern_type', unified)
        self.assertIn('complexity_level', unified)
        self.assertIn('generation_strategy', unified)

    def test_pattern_generation(self):
        """Test pattern generation."""
        # Create simple rules for generation
        test_rules = {
            'generation_parameters': {
                'grid_config': {
                    'spacing': 40,
                    'grid_type': 'square',
                    'dimensions': (200, 200)
                },
                'drawing_config': {
                    'curve_type': 'smooth',
                    'line_thickness': 2
                }
            }
        }

        pattern = self.pattern_generator.generate_pattern(
            test_rules, method='grid_based'
        )

        self.assertIsNotNone(pattern)
        self.assertEqual(len(pattern.shape), 3)  # Should be RGB
        self.assertEqual(pattern.dtype, np.uint8)
        self.assertEqual(pattern.shape[2], 3)  # RGB channels

    def test_pattern_validation(self):
        """Test pattern validation."""
        # Generate a test pattern
        test_rules = {
            'generation_parameters': {
                'grid_config': {'spacing': 40, 'grid_type': 'square'},
                'drawing_config': {'curve_type': 'smooth', 'line_thickness': 2}
            }
        }

        pattern = self.pattern_generator.generate_pattern(test_rules, method='grid_based')

        # Validate the pattern
        validation_results = self.validator.validate_pattern(pattern)

        self.assertIsInstance(validation_results, dict)
        self.assertIn('individual_scores', validation_results)
        self.assertIn('overall_score', validation_results)
        self.assertIn('summary', validation_results)

        # Check score range
        overall_score = validation_results['overall_score']
        self.assertGreaterEqual(overall_score, 0.0)
        self.assertLessEqual(overall_score, 1.0)

    def test_sample_pattern_creation(self):
        """Test sample pattern creation."""
        sample_patterns = create_sample_kolam_patterns()

        self.assertIsInstance(sample_patterns, list)
        self.assertGreater(len(sample_patterns), 0)

        for pattern in sample_patterns:
            self.assertEqual(len(pattern.shape), 3)
            self.assertEqual(pattern.dtype, np.uint8)

    def test_complete_pipeline(self):
        """Test the complete analysis and generation pipeline."""
        print("\n🧪 Testing complete pipeline...")

        # Step 1: Image processing
        self.image_processor.original_image = self.test_image
        processed = self.image_processor.preprocess_image()
        dots = self.image_processor.detect_dots()
        contours = self.image_processor.extract_contours()

        print(f"   ✓ Detected {len(dots)} dots and {len(contours)} contours")

        # Step 2: Feature extraction
        features = self.feature_extractor.extract_features(
            self.test_image, dots, contours
        )

        print(f"   ✓ Extracted {len(features)} features")

        # Step 3: Rule extraction
        rules = self.rule_extractor.extract_design_rules(
            self.test_image, dots, contours
        )

        print(f"   ✓ Extracted rules: {rules['unified_rules']['pattern_type']}")

        # Step 4: Pattern generation
        new_pattern = self.pattern_generator.generate_pattern(
            rules, method='grid_based'
        )

        print(f"   ✓ Generated new pattern: {new_pattern.shape}")

        # Step 5: Validation
        validation = self.validator.validate_pattern(new_pattern)

        print(f"   ✓ Validation score: {validation['overall_score']:.3f}")
        print(f"   ✓ Grade: {validation['summary']['grade']}")

        # All steps should complete successfully
        self.assertIsNotNone(processed)
        self.assertIsNotNone(features)
        self.assertIsNotNone(rules)
        self.assertIsNotNone(new_pattern)
        self.assertIsNotNone(validation)

        # Pipeline should produce reasonable results
        self.assertGreater(len(dots) + len(contours), 0)
        self.assertGreater(validation['overall_score'], 0.0)

        print("   ✅ Complete pipeline test passed!")

    def test_error_handling(self):
        """Test error handling with invalid inputs."""
        # Test with empty image
        empty_image = np.ones((10, 10, 3), dtype=np.uint8) * 255

        # Should not crash, but may return empty results
        self.image_processor.original_image = empty_image
        processed = self.image_processor.preprocess_image()
        dots = self.image_processor.detect_dots()

        self.assertIsNotNone(processed)
        self.assertIsInstance(dots, list)  # May be empty, but should be list

    def test_configuration_loading(self):
        """Test configuration loading and validation."""
        config = load_config()

        self.assertIsInstance(config, dict)
        self.assertIn('image_processing', config)
        self.assertIn('dot_detection', config)
        self.assertIn('pattern_analysis', config)
        self.assertIn('generation', config)

        # Test specific config values
        self.assertIn('target_size', config['image_processing'])
        self.assertIn('threshold_value', config['image_processing'])

class TestUtilityFunctions(unittest.TestCase):
    """Test utility functions and helper methods."""

    def test_config_loading(self):
        """Test configuration loading."""
        config = load_config()
        self.assertIsInstance(config, dict)
        self.assertTrue(len(config) > 0)

    def test_geometric_utils(self):
        """Test geometric utility functions."""
        from src.utils import GeometricUtils

        # Test distance calculation
        p1 = (0, 0)
        p2 = (3, 4)
        distance = GeometricUtils.euclidean_distance(p1, p2)
        self.assertAlmostEqual(distance, 5.0, places=5)

        # Test angle calculation
        p1 = (0, 1)
        p2 = (0, 0)
        p3 = (1, 0)
        angle = GeometricUtils.angle_between_points(p1, p2, p3)
        self.assertAlmostEqual(angle, np.pi/2, places=5)

def run_tests():
    """Run all tests."""
    print("🧪 Running Kolam Pattern Analyzer Tests...")
    print("=" * 50)

    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestKolamPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestUtilityFunctions))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Print summary
    print("\n" + "=" * 50)
    if result.wasSuccessful():
        print("✅ All tests passed successfully!")
        print(f"   Ran {result.testsRun} tests")
    else:
        print("❌ Some tests failed!")
        print(f"   Ran {result.testsRun} tests")
        print(f"   Failures: {len(result.failures)}")
        print(f"   Errors: {len(result.errors)}")

        if result.failures:
            print("\n📋 Failures:")
            for test, traceback in result.failures:
                print(f"   • {test}: {traceback}")

        if result.errors:
            print("\n🚨 Errors:")
            for test, traceback in result.errors:
                print(f"   • {test}: {traceback}")

    return result.wasSuccessful()

if __name__ == "__main__":
    # Import required libraries for testing
    import numpy as np

    success = run_tests()
    sys.exit(0 if success else 1)
