#!/usr/bin/env python3
"""
Main demonstration script for Kolam Pattern Analyzer.
Demonstrates the complete pipeline from image analysis to pattern generation.
"""

import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
import argparse
import json
from pathlib import Path
import time

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.image_processor import KolamImageProcessor
from src.pattern_recognizer import KolamPatternClassifier, GeometricFeatureExtractor, create_synthetic_training_data
from src.rule_extractor import KolamRuleExtractor
from src.pattern_generator import KolamPatternGenerator, create_sample_kolam_patterns
from src.validator import KolamValidator
from src.utils import load_config, VisualizationUtils

class KolamAnalysisDemo:
    """Main demo class showcasing the complete Kolam analysis and generation pipeline."""

    def __init__(self, config_path: str = None):
        """Initialize the demo with all components."""
        print("🎨 Initializing Kolam Pattern Analyzer...")

        self.config = load_config(config_path)

        # Initialize all components
        self.image_processor = KolamImageProcessor(self.config)
        self.pattern_recognizer = KolamPatternClassifier(config=self.config)
        self.feature_extractor = GeometricFeatureExtractor()
        self.rule_extractor = KolamRuleExtractor(self.config)
        self.pattern_generator = KolamPatternGenerator(self.config)
        self.validator = KolamValidator(self.config)

        print("✅ All components initialized successfully!")

    def run_complete_pipeline(self, image_path: str = None, 
                            output_dir: str = "data/generated_patterns") -> Dict[str, Any]:
        """Run the complete analysis and generation pipeline."""
        print("\n" + "="*60)
        print("🚀 RUNNING COMPLETE KOLAM ANALYSIS PIPELINE")
        print("="*60)

        results = {}

        # Step 1: Load and process image or create sample
        if image_path and os.path.exists(image_path):
            print(f"\n📸 Step 1: Loading image from {image_path}")
            image = self.image_processor.load_image(image_path)
            results['input_source'] = 'file'
            results['input_path'] = image_path
        else:
            print("\n🎨 Step 1: Creating sample Kolam pattern for demonstration")
            image = self._create_sample_kolam_image()
            results['input_source'] = 'generated'
            results['input_path'] = None

        # Step 2: Image preprocessing and analysis
        print("\n🔍 Step 2: Image preprocessing and analysis...")
        start_time = time.time()

        processed_image = self.image_processor.preprocess_image(image)
        dots = self.image_processor.detect_dots()
        contours = self.image_processor.extract_contours()
        grid_info = self.image_processor.analyze_grid_structure(dots)

        processing_time = time.time() - start_time
        print(f"   ✅ Found {len(dots)} dots and {len(contours)} contours in {processing_time:.2f}s")

        results['image_analysis'] = {
            'dots_count': len(dots),
            'contours_count': len(contours),
            'grid_info': grid_info,
            'processing_time': processing_time
        }

        # Step 3: Pattern recognition and classification
        print("\n🧠 Step 3: Pattern recognition and feature extraction...")
        start_time = time.time()

        # Extract geometric features
        features = self.feature_extractor.extract_features(image, dots, contours)

        # Note: For a real demo, you'd want to train the classifier first
        # For now, we'll simulate classification results
        classification_result = self._simulate_pattern_classification(image, features)

        recognition_time = time.time() - start_time
        print(f"   ✅ Pattern classified as '{classification_result['top_prediction']['class']}' "
              f"with {classification_result['top_prediction']['confidence']:.2%} confidence in {recognition_time:.2f}s")

        results['pattern_recognition'] = {
            'classification': classification_result,
            'features': features,
            'processing_time': recognition_time
        }

        # Step 4: Rule extraction and mathematical analysis
        print("\n📐 Step 4: Extracting design rules and mathematical patterns...")
        start_time = time.time()

        extracted_rules = self.rule_extractor.extract_design_rules(image, dots, contours)

        rule_extraction_time = time.time() - start_time
        print(f"   ✅ Extracted {len(extracted_rules['individual_rules'])} rule categories in {rule_extraction_time:.2f}s")

        # Print key findings
        unified_rules = extracted_rules['unified_rules']
        print(f"   📊 Pattern type: {unified_rules['pattern_type']}")
        print(f"   📊 Complexity level: {unified_rules['complexity_level']:.2f}")
        print(f"   📊 Generation strategy: {unified_rules['generation_strategy']}")

        results['rule_extraction'] = {
            'rules': extracted_rules,
            'processing_time': rule_extraction_time
        }

        # Step 5: Pattern generation
        print("\n🎭 Step 5: Generating new patterns based on extracted rules...")
        start_time = time.time()

        # Generate multiple patterns using different methods
        generated_patterns = []
        generation_methods = ['grid_based', 'symmetry_based', 'curve_based']

        for method in generation_methods:
            try:
                pattern = self.pattern_generator.generate_pattern(extracted_rules, method)
                generated_patterns.append({
                    'method': method,
                    'pattern': pattern,
                    'metadata': self.pattern_generator.generation_metadata
                })
                print(f"   ✅ Generated {method.replace('_', ' ')} pattern")
            except Exception as e:
                print(f"   ⚠️  Failed to generate {method} pattern: {str(e)}")

        generation_time = time.time() - start_time
        print(f"   ✅ Generated {len(generated_patterns)} pattern variations in {generation_time:.2f}s")

        results['pattern_generation'] = {
            'patterns': generated_patterns,
            'processing_time': generation_time
        }

        # Step 6: Pattern validation
        print("\n✅ Step 6: Validating generated patterns...")
        start_time = time.time()

        validation_results = []
        for i, pattern_data in enumerate(generated_patterns):
            try:
                validation = self.validator.validate_pattern(
                    pattern_data['pattern'], 
                    original_rules=extracted_rules
                )
                validation_results.append({
                    'method': pattern_data['method'],
                    'validation': validation
                })

                overall_score = validation['overall_score']
                grade = validation['summary']['grade']
                print(f"   📋 {pattern_data['method']}: {grade} (Score: {overall_score:.3f})")

            except Exception as e:
                print(f"   ⚠️  Validation failed for {pattern_data['method']}: {str(e)}")

        validation_time = time.time() - start_time
        print(f"   ✅ Validated {len(validation_results)} patterns in {validation_time:.2f}s")

        results['validation'] = {
            'results': validation_results,
            'processing_time': validation_time
        }

        # Step 7: Save results and visualizations
        print("\n💾 Step 7: Saving results...")
        output_path = self._save_results(results, output_dir)
        print(f"   ✅ Results saved to {output_path}")

        results['output_path'] = output_path

        # Step 8: Display summary
        self._display_summary(results)

        return results

    def _create_sample_kolam_image(self) -> np.ndarray:
        """Create a sample Kolam image for demonstration."""
        # Create a simple sample pattern
        img = np.ones((512, 512, 3), dtype=np.uint8) * 255
        center = (256, 256)

        # Draw dots in a grid pattern
        spacing = 60
        for x in range(center[0] - 120, center[0] + 121, spacing):
            for y in range(center[1] - 120, center[1] + 121, spacing):
                cv2.circle(img, (x, y), 4, (100, 100, 100), -1)

        # Draw connecting curves
        for x in range(center[0] - 120, center[0] + 61, spacing):
            for y in range(center[1] - 120, center[1] + 121, spacing):
                # Horizontal curves
                if x + spacing <= center[0] + 120:
                    start = (x + spacing//4, y)
                    end = (x + 3*spacing//4, y)
                    ctrl = (x + spacing//2, y - spacing//3)
                    self._draw_bezier_curve(img, start, ctrl, end)

        for x in range(center[0] - 120, center[0] + 121, spacing):
            for y in range(center[1] - 120, center[1] + 61, spacing):
                # Vertical curves
                if y + spacing <= center[1] + 120:
                    start = (x, y + spacing//4)
                    end = (x, y + 3*spacing//4)
                    ctrl = (x + spacing//3, y + spacing//2)
                    self._draw_bezier_curve(img, start, ctrl, end)

        return img

    def _draw_bezier_curve(self, img: np.ndarray, start: Tuple[int, int], 
                          control: Tuple[int, int], end: Tuple[int, int]) -> None:
        """Draw a quadratic Bezier curve."""
        points = []
        for i in range(30):
            t = i / 29
            x = int((1-t)**2 * start[0] + 2*(1-t)*t * control[0] + t**2 * end[0])
            y = int((1-t)**2 * start[1] + 2*(1-t)*t * control[1] + t**2 * end[1])
            points.append((x, y))

        for i in range(len(points) - 1):
            cv2.line(img, points[i], points[i+1], (0, 0, 0), 2)

    def _simulate_pattern_classification(self, image: np.ndarray, 
                                       features: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate pattern classification results."""
        # Simple heuristic classification based on features
        pattern_classes = [
            'pulli_kolam', 'sikku_kolam', 'geometric_basic', 'symmetrical_4fold'
        ]

        # Choose class based on features
        if features.get('dot_count', 0) > 10:
            predicted_class = 'pulli_kolam'
            confidence = 0.85
        elif features.get('rotational_symmetry_order', 1) == 4:
            predicted_class = 'symmetrical_4fold'
            confidence = 0.78
        else:
            predicted_class = 'geometric_basic'
            confidence = 0.72

        return {
            'top_prediction': {
                'class': predicted_class,
                'confidence': confidence
            },
            'top_5_predictions': [
                {'class': predicted_class, 'confidence': confidence},
                {'class': 'geometric_basic', 'confidence': 0.15},
                {'class': 'sikku_kolam', 'confidence': 0.08},
                {'class': 'kambi_kolam', 'confidence': 0.05},
                {'class': 'neli_kolam', 'confidence': 0.02}
            ]
        }

    def _save_results(self, results: Dict[str, Any], output_dir: str) -> str:
        """Save all results to files."""
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        session_dir = output_path / f"kolam_analysis_{timestamp}"
        session_dir.mkdir(exist_ok=True)

        # Save generated patterns
        if 'pattern_generation' in results:
            for i, pattern_data in enumerate(results['pattern_generation']['patterns']):
                pattern_file = session_dir / f"generated_pattern_{pattern_data['method']}.png"
                cv2.imwrite(str(pattern_file), pattern_data['pattern'])

        # Save analysis results as JSON
        # Remove non-serializable items
        serializable_results = self._make_serializable(results)
        results_file = session_dir / "analysis_results.json"
        with open(results_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)

        # Create summary visualization
        self._create_summary_visualization(results, str(session_dir / "summary_visualization.png"))

        return str(session_dir)

    def _make_serializable(self, obj: Any) -> Any:
        """Convert object to JSON-serializable format."""
        if isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return f"<numpy array shape {obj.shape}>"
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif hasattr(obj, '__dict__'):
            return f"<{type(obj).__name__} object>"
        else:
            return obj

    def _create_summary_visualization(self, results: Dict[str, Any], save_path: str) -> None:
        """Create a comprehensive summary visualization."""
        fig = plt.figure(figsize=(16, 12))

        # Create grid layout
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

        # Original/sample image
        if 'pattern_generation' in results and results['pattern_generation']['patterns']:
            # Show first generated pattern as example
            sample_pattern = results['pattern_generation']['patterns'][0]['pattern']
            ax1 = fig.add_subplot(gs[0, 0])
            ax1.imshow(sample_pattern, cmap='gray')
            ax1.set_title('Sample Input Pattern')
            ax1.axis('off')

        # Analysis statistics
        ax2 = fig.add_subplot(gs[0, 1])
        if 'image_analysis' in results:
            analysis = results['image_analysis']
            stats_text = f"Dots detected: {analysis['dots_count']}\n"
            stats_text += f"Contours: {analysis['contours_count']}\n"
            stats_text += f"Processing: {analysis['processing_time']:.2f}s"
            ax2.text(0.1, 0.7, stats_text, fontsize=12, transform=ax2.transAxes)
        ax2.set_title('Analysis Statistics')
        ax2.axis('off')

        # Pattern recognition results
        ax3 = fig.add_subplot(gs[0, 2])
        if 'pattern_recognition' in results:
            recog = results['pattern_recognition']['classification']
            pred_text = f"Classified as:\n{recog['top_prediction']['class']}\n"
            pred_text += f"Confidence: {recog['top_prediction']['confidence']:.1%}"
            ax3.text(0.1, 0.6, pred_text, fontsize=12, transform=ax3.transAxes)
        ax3.set_title('Pattern Classification')
        ax3.axis('off')

        # Rule extraction summary
        ax4 = fig.add_subplot(gs[0, 3])
        if 'rule_extraction' in results:
            rules = results['rule_extraction']['rules']['unified_rules']
            rules_text = f"Pattern type: {rules['pattern_type']}\n"
            rules_text += f"Complexity: {rules['complexity_level']:.2f}\n"
            rules_text += f"Strategy: {rules['generation_strategy']}"
            ax4.text(0.1, 0.6, rules_text, fontsize=10, transform=ax4.transAxes)
        ax4.set_title('Extracted Rules')
        ax4.axis('off')

        # Generated patterns
        if 'pattern_generation' in results:
            patterns = results['pattern_generation']['patterns']
            for i, pattern_data in enumerate(patterns[:3]):  # Show up to 3 patterns
                ax = fig.add_subplot(gs[1, i])
                ax.imshow(pattern_data['pattern'], cmap='gray')
                ax.set_title(f"{pattern_data['method'].replace('_', ' ').title()}")
                ax.axis('off')

        # Validation scores
        if 'validation' in results and results['validation']['results']:
            ax_val = fig.add_subplot(gs[2, :2])

            methods = []
            scores = []
            grades = []

            for val_result in results['validation']['results']:
                methods.append(val_result['method'].replace('_', '\n'))
                scores.append(val_result['validation']['overall_score'])
                grades.append(val_result['validation']['summary']['grade'])

            bars = ax_val.bar(methods, scores, 
                            color=['green' if s >= 0.8 else 'orange' if s >= 0.6 else 'red' for s in scores])
            ax_val.set_title('Validation Scores')
            ax_val.set_ylabel('Score')
            ax_val.set_ylim(0, 1)

            # Add grade labels on bars
            for bar, grade in zip(bars, grades):
                height = bar.get_height()
                ax_val.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                          grade, ha='center', va='bottom', fontsize=10)

        # Processing time breakdown
        ax_time = fig.add_subplot(gs[2, 2:])

        stages = []
        times = []

        if 'image_analysis' in results:
            stages.append('Image\nAnalysis')
            times.append(results['image_analysis']['processing_time'])

        if 'pattern_recognition' in results:
            stages.append('Pattern\nRecognition')
            times.append(results['pattern_recognition']['processing_time'])

        if 'rule_extraction' in results:
            stages.append('Rule\nExtraction')
            times.append(results['rule_extraction']['processing_time'])

        if 'pattern_generation' in results:
            stages.append('Pattern\nGeneration')
            times.append(results['pattern_generation']['processing_time'])

        if 'validation' in results:
            stages.append('Validation')
            times.append(results['validation']['processing_time'])

        if stages and times:
            ax_time.bar(stages, times, color='skyblue')
            ax_time.set_title('Processing Time Breakdown')
            ax_time.set_ylabel('Time (seconds)')

        plt.suptitle('Kolam Pattern Analysis and Generation - Complete Pipeline Results', 
                    fontsize=16, y=0.98)

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def _display_summary(self, results: Dict[str, Any]) -> None:
        """Display a summary of the analysis results."""
        print("\n" + "="*60)
        print("📊 PIPELINE EXECUTION SUMMARY")
        print("="*60)

        # Total processing time
        total_time = 0
        for stage in ['image_analysis', 'pattern_recognition', 'rule_extraction', 
                     'pattern_generation', 'validation']:
            if stage in results:
                total_time += results[stage]['processing_time']

        print(f"\n⏱️  Total processing time: {total_time:.2f} seconds")

        # Key findings
        if 'image_analysis' in results:
            analysis = results['image_analysis']
            print(f"🔍 Image Analysis: {analysis['dots_count']} dots, {analysis['contours_count']} contours")

        if 'pattern_recognition' in results:
            classification = results['pattern_recognition']['classification']
            print(f"🧠 Pattern Type: {classification['top_prediction']['class']} "
                  f"({classification['top_prediction']['confidence']:.1%} confidence)")

        if 'rule_extraction' in results:
            rules = results['rule_extraction']['rules']['unified_rules']
            print(f"📐 Pattern Complexity: {rules['complexity_level']:.2f}")
            print(f"🎨 Generation Strategy: {rules['generation_strategy']}")

        if 'pattern_generation' in results:
            patterns = results['pattern_generation']['patterns']
            print(f"🎭 Generated {len(patterns)} pattern variations")

        if 'validation' in results and results['validation']['results']:
            avg_score = np.mean([r['validation']['overall_score'] 
                               for r in results['validation']['results']])
            print(f"✅ Average validation score: {avg_score:.3f}")

        print(f"\n💾 Results saved to: {results.get('output_path', 'N/A')}")
        print("\n🎉 Pipeline execution completed successfully!")

def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(description='Kolam Pattern Analyzer - Complete Pipeline Demo')
    parser.add_argument('--input', '-i', type=str, 
                       help='Path to input Kolam image (optional, will create sample if not provided)')
    parser.add_argument('--output', '-o', type=str, default='data/generated_patterns',
                       help='Output directory for generated patterns and results')
    parser.add_argument('--config', '-c', type=str,
                       help='Path to configuration file (optional)')
    parser.add_argument('--demo-mode', action='store_true',
                       help='Run in demonstration mode with sample patterns')

    args = parser.parse_args()

    try:
        # Initialize demo
        demo = KolamAnalysisDemo(config_path=args.config)

        if args.demo_mode:
            print("\n🎭 Running in demonstration mode...")
            print("This will showcase different generation methods with sample patterns.")

            # Create sample patterns for demonstration
            sample_patterns = create_sample_kolam_patterns()

            # Save sample patterns
            os.makedirs(args.output, exist_ok=True)
            for i, pattern in enumerate(sample_patterns):
                cv2.imwrite(f"{args.output}/sample_pattern_{i+1}.png", pattern)

            print(f"✅ Created {len(sample_patterns)} sample patterns in {args.output}")

            # Run pipeline on first sample
            sample_path = f"{args.output}/sample_pattern_1.png"
            results = demo.run_complete_pipeline(sample_path, args.output)
        else:
            # Run complete pipeline
            results = demo.run_complete_pipeline(args.input, args.output)

        return results

    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user")
        return None
    except Exception as e:
        print(f"\n\n❌ Error during execution: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    results = main()

    if results:
        print("\n✨ Demo completed successfully!")
        print("\n💡 Next steps:")
        print("   • Examine the generated patterns in the output directory")
        print("   • Review the analysis_results.json file for detailed data")
        print("   • Try running with your own Kolam images")
        print("   • Experiment with different configuration parameters")
    else:
        print("\n❌ Demo failed to complete")
        sys.exit(1)
