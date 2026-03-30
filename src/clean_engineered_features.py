import pandas as pd
import numpy as np
import logging
import json
from pathlib import Path

class EngineeredFeaturesCleaner:
    def __init__(self,
                 data_path="/home/roberto/Desktop/football_model/data/processed/engineered_features.csv"):
        self.data_path = data_path
        self.df = None
        self.cleaning_report = {}

        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger(__name__)

    def load_data(self):
        try:
            self.df = pd.read_csv(self.data_path)
            self.logger.info(f"Loaded {self.df.shape[0]} rows × {self.df.shape[1]} columns")
            self.cleaning_report['original_shape'] = self.df.shape
            return True
        except Exception as e:
            self.logger.error(f"Failed to load data: {e}")
            return False

    def identify_problematic_columns(self):
        # Completely empty columns
        empty_cols = [col for col in self.df.columns
                      if self.df[col].isnull().sum() == len(self.df)]

        # Columns with >70% missing — drop them (NOT fill with -999)
        high_missing_cols = [col for col in self.df.columns
                             if self.df[col].isnull().sum() / len(self.df) > 0.70
                             and col not in empty_cols]

        # Duplicated column names
        duplicated_names = list(self.df.columns[self.df.columns.duplicated()])

        # Pairs of identical columns (same values)
        identical_cols = []
        cols = list(self.df.columns)
        numeric_df = self.df.select_dtypes(include=[np.number])
        numeric_cols = list(numeric_df.columns)
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                if numeric_df[numeric_cols[i]].equals(numeric_df[numeric_cols[j]]):
                    identical_cols.append((numeric_cols[i], numeric_cols[j]))

        self.logger.info(f"Found {len(empty_cols)} completely empty columns")
        self.logger.info(f"Found {len(high_missing_cols)} columns with >70% missing values")
        self.logger.info(f"Found {len(duplicated_names)} duplicated column names")
        self.logger.info(f"Found {len(identical_cols)} pairs of identical columns")

        return {
            'empty_columns':       empty_cols,
            'high_missing_columns': high_missing_cols,
            'duplicated_names':    duplicated_names,
            'identical_columns':   identical_cols,
        }

    def remove_problematic_columns(self, problematic_cols):
        cols_to_remove = set()

        # Remove completely empty columns
        cols_to_remove.update(problematic_cols['empty_columns'])

        # Remove high missing columns — dropping is safer than filling with -999
        cols_to_remove.update(problematic_cols['high_missing_columns'])

        # For identical column pairs, remove the second one
        for col1, col2 in problematic_cols['identical_columns']:
            cols_to_remove.add(col2)

        # For duplicated names, keep first occurrence only
        seen = set()
        for col in self.df.columns:
            if col in problematic_cols['duplicated_names']:
                if col in seen:
                    cols_to_remove.add(col)
                seen.add(col)

        # Only remove columns that actually exist
        cols_to_remove = [c for c in cols_to_remove if c in self.df.columns]

        self.logger.info(f"Removing {len(cols_to_remove)} problematic columns")
        self.cleaning_report['removed_columns'] = {
            'count': len(cols_to_remove),
            'names': list(cols_to_remove)
        }

        self.df.drop(columns=cols_to_remove, inplace=True)
        self.logger.info(f"Shape after column removal: {self.df.shape}")

    def handle_missing_values(self):
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.df.select_dtypes(include=['object']).columns.tolist()

        self.logger.info(f"Handling missing values: {len(numeric_cols)} numeric, {len(categorical_cols)} categorical columns")

        # Numeric: always use median — safe, fast, no leakage risk
        filled_numeric = 0
        for col in numeric_cols:
            missing = self.df[col].isnull().sum()
            if missing > 0:
                median_val = self.df[col].median()
                self.df[col].fillna(median_val, inplace=True)
                filled_numeric += 1

        self.logger.info(f"Filled {filled_numeric} numeric columns with median")

        # Categorical: use mode
        filled_cat = 0
        for col in categorical_cols:
            missing = self.df[col].isnull().sum()
            if missing > 0:
                mode_val = self.df[col].mode()
                fill_val = mode_val[0] if len(mode_val) > 0 else 'Unknown'
                self.df[col].fillna(fill_val, inplace=True)
                filled_cat += 1

        self.logger.info(f"Filled {filled_cat} categorical columns with mode")

        # Replace any infinite values with column median
        numeric_df = self.df.select_dtypes(include=[np.number])
        inf_count = np.isinf(numeric_df).sum().sum()
        if inf_count > 0:
            self.logger.warning(f"Replacing {inf_count} infinite values with column medians")
            for col in numeric_cols:
                inf_mask = np.isinf(self.df[col])
                if inf_mask.sum() > 0:
                    self.df.loc[inf_mask, col] = self.df[col].replace([np.inf, -np.inf], np.nan).median()

        final_missing = self.df.isnull().sum().sum()
        self.cleaning_report['final_missing_values'] = int(final_missing)
        self.logger.info(f"Final missing values: {final_missing}")

    def validate_data_integrity(self):
        missing_summary = self.df.isnull().sum()
        columns_with_missing = missing_summary[missing_summary > 0]

        numeric_data = self.df.select_dtypes(include=[np.number])
        infinite_values = int(np.isinf(numeric_data).sum().sum())

        self.cleaning_report['final_validation'] = {
            'remaining_missing_values': int(missing_summary.sum()),
            'columns_with_missing':     columns_with_missing.to_dict(),
            'infinite_values':          infinite_values,
            'final_shape':              self.df.shape,
        }

        self.logger.info(f"Validation complete — shape: {self.df.shape}")
        self.logger.info(f"Remaining missing: {missing_summary.sum()}")
        self.logger.info(f"Infinite values: {infinite_values}")

    def save_cleaned_data(self,
                          output_path="/home/roberto/Desktop/football_model/data/processed/engineered_features_cleaned.csv"):
        """
        Saves to engineered_features_cleaned.csv — this is the file
        train_model.py reads. Do NOT change the output path.
        """
        self.df.to_csv(output_path, index=False)
        self.cleaning_report['output_path'] = output_path
        self.logger.info(f"Cleaned data saved to {output_path}")

    def generate_cleaning_report(self):
        report_path = "/home/roberto/Desktop/football_model/data/processed/cleaning_report.json"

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

        serializable_report = convert_numpy_types(self.cleaning_report)

        with open(report_path, 'w') as f:
            json.dump(serializable_report, f, indent=2, default=str)

        self.logger.info(f"Cleaning report saved to {report_path}")

        print("\n" + "=" * 60)
        print("DATA CLEANING SUMMARY")
        print("=" * 60)
        print(f"Original shape:    {self.cleaning_report.get('original_shape', 'Unknown')}")
        print(f"Final shape:       {self.cleaning_report['final_validation']['final_shape']}")
        print(f"Columns removed:   {self.cleaning_report['removed_columns']['count']}")
        print(f"Missing values:    {self.cleaning_report['final_validation']['remaining_missing_values']}")
        print(f"Infinite values:   {self.cleaning_report['final_validation']['infinite_values']}")

    def run_full_cleaning(self):
        self.logger.info("Starting engineered features cleaning pipeline...")

        if not self.load_data():
            return False

        problematic_cols = self.identify_problematic_columns()
        self.remove_problematic_columns(problematic_cols)
        self.handle_missing_values()
        self.validate_data_integrity()
        self.save_cleaned_data()
        self.generate_cleaning_report()

        self.logger.info("Cleaning pipeline complete!")
        return True


if __name__ == "__main__":
    cleaner = EngineeredFeaturesCleaner()
    success = cleaner.run_full_cleaning()

    if success:
        print("\n✓ Cleaning completed successfully!")
        print("Cleaned data saved to: /home/roberto/Desktop/football_model/data/processed/engineered_features_cleaned.csv")
        print("Report saved to:       /home/roberto/Desktop/football_model/data/processed/cleaning_report.json")
    else:
        print("\n✗ Cleaning failed!")