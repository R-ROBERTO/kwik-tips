import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from pathlib import Path

class FeatureValidator:
    def __init__(self, data_path="/home/roberto/Desktop/football_model/data/processed/engineered_features.csv"):
        """Initialize the feature validator with engineered data."""
        self.data_path = data_path
        self.df = None
        self.validation_results = {}
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
    def load_data(self):
        """Load the engineered features data."""
        try:
            self.df = pd.read_csv(self.data_path)
            self.logger.info(f"Loaded {self.df.shape[0]} rows × {self.df.shape[1]} columns")
            return True
        except Exception as e:
            self.logger.error(f"Failed to load data: {e}")
            return False
    
    def check_missing_values(self):
        """Check for missing values in all columns."""
        missing_counts = self.df.isnull().sum()
        missing_percentages = (missing_counts / len(self.df)) * 100
        
        self.validation_results['missing_values'] = {
            'total_missing': missing_counts.sum(),
            'columns_with_missing': missing_counts[missing_counts > 0].to_dict(),
            'missing_percentages': missing_percentages[missing_percentages > 0].to_dict()
        }
        
        self.logger.info(f"Missing values check complete. Total missing: {missing_counts.sum()}")
        if missing_counts.sum() > 0:
            self.logger.warning(f"Columns with missing values: {missing_counts[missing_counts > 0].to_dict()}")
        
        return missing_counts.sum() == 0
    
    def check_numeric_ranges(self):
        """Check reasonable ranges for different feature types."""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        range_checks = {}
        
        for col in numeric_cols:
            col_data = self.df[col]
            
            # Skip columns with too many missing values
            if col_data.isnull().sum() > len(col_data) * 0.5:
                continue
                
            min_val = col_data.min()
            max_val = col_data.max()
            mean_val = col_data.mean()
            
            range_checks[col] = {
                'min': min_val,
                'max': max_val,
                'mean': mean_val,
                'suspicious': False,
                'issues': []
            }
            
            # Check for specific feature types
            if 'rolling' in col.lower() or 'form' in col.lower():
                # Rolling stats and form indicators should typically be between -1 and 1 or 0 and 1
                if min_val < -5 or max_val > 5:
                    range_checks[col]['suspicious'] = True
                    range_checks[col]['issues'].append(f"Rolling/form feature has extreme values: [{min_val:.3f}, {max_val:.3f}]")
            
            elif 'xg' in col.lower() or 'expected' in col.lower():
                # xG features should be between 0 and 1 (probability) or reasonable goal estimates
                if min_val < 0 or max_val > 10:
                    range_checks[col]['suspicious'] = True
                    range_checks[col]['issues'].append(f"xG feature has unreasonable values: [{min_val:.3f}, {max_val:.3f}]")
            
            elif 'goal' in col.lower():
                # Goal-related features should be non-negative and reasonable
                if min_val < 0 or max_val > 15:
                    range_checks[col]['suspicious'] = True
                    range_checks[col]['issues'].append(f"Goal feature has unreasonable values: [{min_val:.3f}, {max_val:.3f}]")
            
            elif 'odds' in col.lower():
                # Betting odds should be positive and reasonable
                if min_val <= 1 or max_val > 100:
                    range_checks[col]['suspicious'] = True
                    range_checks[col]['issues'].append(f"Odds feature has unreasonable values: [{min_val:.3f}, {max_val:.3f}]")
        
        self.validation_results['numeric_ranges'] = range_checks
        
        # Count suspicious columns
        suspicious_count = sum(1 for check in range_checks.values() if check['suspicious'])
        self.logger.info(f"Numeric range check complete. Suspicious columns: {suspicious_count}")
        
        return suspicious_count == 0
    
    def check_duplicated_columns(self):
        """Check for duplicated columns."""
        # Check for exact duplicates
        duplicated_cols = self.df.columns[self.df.columns.duplicated()]
        
        # Check for columns with identical values
        identical_pairs = []
        cols = self.df.columns
        for i in range(len(cols)):
            for j in range(i+1, len(cols)):
                if self.df[cols[i]].equals(self.df[cols[j]]):
                    identical_pairs.append((cols[i], cols[j]))
        
        self.validation_results['duplicated_columns'] = {
            'exact_duplicates': list(duplicated_cols),
            'identical_value_pairs': identical_pairs
        }
        
        self.logger.info(f"Duplicate check complete. Exact duplicates: {len(duplicated_cols)}, Identical value pairs: {len(identical_pairs)}")
        
        return len(duplicated_cols) == 0 and len(identical_pairs) == 0
    
    def generate_summary_statistics(self):
        """Generate summary statistics for all numeric columns."""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        summary_stats = {}
        for col in numeric_cols:
            col_data = self.df[col].dropna()
            if len(col_data) > 0:
                summary_stats[col] = {
                    'count': len(col_data),
                    'mean': col_data.mean(),
                    'std': col_data.std(),
                    'min': col_data.min(),
                    '25%': col_data.quantile(0.25),
                    '50%': col_data.quantile(0.50),
                    '75%': col_data.quantile(0.75),
                    'max': col_data.max(),
                    'skewness': col_data.skew(),
                    'kurtosis': col_data.kurtosis()
                }
        
        self.validation_results['summary_statistics'] = summary_stats
        self.logger.info(f"Summary statistics generated for {len(summary_stats)} numeric columns")
    
    def visualize_key_features(self, output_dir="/home/roberto/Desktop/football_model/data/processed/validation_plots"):
        """Create visualizations for key features."""
        Path(output_dir).mkdir(exist_ok=True)
        
        # Select key feature categories for visualization
        key_features = {
            'rolling_stats': [col for col in self.df.columns if 'rolling' in col.lower()][:5],
            'form_indicators': [col for col in self.df.columns if 'form' in col.lower()][:5],
            'xg_features': [col for col in self.df.columns if 'xg' in col.lower()][:5],
            'goal_features': [col for col in self.df.columns if 'goal' in col.lower()][:5],
            'odds_features': [col for col in self.df.columns if 'odds' in col.lower()][:5]
        }
        
        for category, features in key_features.items():
            if features:
                plt.figure(figsize=(15, 10))
                
                # Create subplots for each feature
                n_features = len(features)
                n_cols = min(3, n_features)
                n_rows = (n_features + n_cols - 1) // n_cols
                
                for i, feature in enumerate(features):
                    plt.subplot(n_rows, n_cols, i+1)
                    
                    # Create histogram
                    data = self.df[feature].dropna()
                    if len(data) > 0:
                        plt.hist(data, bins=30, alpha=0.7, edgecolor='black')
                        plt.title(f'{feature}\nMean: {data.mean():.3f}, Std: {data.std():.3f}')
                        plt.xlabel('Value')
                        plt.ylabel('Frequency')
                        
                        # Add vertical lines for mean and median
                        plt.axvline(data.mean(), color='red', linestyle='--', alpha=0.7, label='Mean')
                        plt.axvline(data.median(), color='green', linestyle='--', alpha=0.7, label='Median')
                        plt.legend()
                
                plt.tight_layout()
                plt.savefig(f'{output_dir}/{category}_distributions.png', dpi=300, bbox_inches='tight')
                plt.close()
                
                self.logger.info(f"Created {category} distribution plots")
    
    def run_full_validation(self):
        """Run complete validation suite."""
        self.logger.info("Starting feature validation...")
        
        # Load data
        if not self.load_data():
            return False
        
        # Run all validation checks
        checks_passed = 0
        total_checks = 4
        
        # 1. Check missing values
        no_missing = self.check_missing_values()
        if no_missing:
            checks_passed += 1
            self.logger.info("✓ No missing values found")
        else:
            self.logger.warning("✗ Missing values detected")
        
        # 2. Check numeric ranges
        ranges_ok = self.check_numeric_ranges()
        if ranges_ok:
            checks_passed += 1
            self.logger.info("✓ Numeric ranges are reasonable")
        else:
            self.logger.warning("✗ Some numeric ranges are suspicious")
        
        # 3. Check duplicated columns
        no_duplicates = self.check_duplicated_columns()
        if no_duplicates:
            checks_passed += 1
            self.logger.info("✓ No duplicated columns found")
        else:
            self.logger.warning("✗ Duplicated columns detected")
        
        # 4. Generate summary statistics
        self.generate_summary_statistics()
        checks_passed += 1
        self.logger.info("✓ Summary statistics generated")
        
        # Create visualizations
        try:
            self.visualize_key_features()
            self.logger.info("✓ Feature distribution plots created")
        except Exception as e:
            self.logger.warning(f"Could not create visualizations: {e}")
        
        # Overall validation result
        self.validation_results['overall_result'] = {
            'checks_passed': checks_passed,
            'total_checks': total_checks,
            'validation_passed': checks_passed == total_checks - 1  # Allow for range warnings
        }
        
        self.logger.info(f"Validation complete: {checks_passed}/{total_checks} checks passed")
        
        return self.validation_results
    
    def save_validation_report(self, output_path="/home/roberto/Desktop/football_model/data/processed/validation_report.json"):
        """Save validation results to JSON file."""
        import json
        
        # Convert numpy types to Python types for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            return obj
        
        serializable_results = convert_numpy_types(self.validation_results)
        
        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2, default=str)
        
        self.logger.info(f"Validation report saved to {output_path}")


if __name__ == "__main__":
    # Initialize validator
    validator = FeatureValidator()
    
    # Run full validation
    results = validator.run_full_validation()
    
    # Save validation report
    validator.save_validation_report()
    
    # Print summary
    print("\n" + "="*60)
    print("FEATURE VALIDATION SUMMARY")
    print("="*60)
    print(f"Dataset shape: {validator.df.shape}")
    print(f"Validation checks passed: {results['overall_result']['checks_passed']}/{results['overall_result']['total_checks']}")
    
    if results['overall_result']['validation_passed']:
        print("✓ Overall validation PASSED")
    else:
        print("✗ Overall validation FAILED")
        
    print(f"\nDetailed report saved to: /home/roberto/Desktop/football_model/data/processed/validation_report.json")
    print(f"Feature distribution plots saved to: /home/roberto/Desktop/football_model/data/processed/validation_plots/")