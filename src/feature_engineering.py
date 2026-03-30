import pandas as pd
import numpy as np
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import warnings

warnings.filterwarnings('ignore')


class DataCleaner:
    """
    Enhanced data cleaning class with comprehensive logging, quality checks, and 1H/2H feature engineering.
    """

    def __init__(self, data_path: str = "data/raw/combined_data.csv",
                 output_path: str = "data/processed/cleaned_data.csv"):
        self.data_path = data_path
        self.output_path = output_path
        self.df = None
        self.cleaning_log = []
        self.missing_report = {}
        self.rows_removed = {}
        self.engineered_features = {}

        log_dir = "logs"
        os.makedirs(log_dir, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(f"{log_dir}/data_cleaning.log"),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def load_data(self) -> pd.DataFrame:
        try:
            self.df = pd.read_csv(self.data_path)
            self.logger.info(f"Loaded {len(self.df)} rows from {self.data_path}")
            self.logger.info(f"Memory usage: {self.df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")
            self.cleaning_log.append(f"Initial load: {len(self.df)} rows, {len(self.df.columns)} columns")
            return self.df
        except MemoryError:
            self.logger.warning("Memory error with standard loading, trying chunked approach")
            chunk_list = []
            for chunk in pd.read_csv(self.data_path, chunksize=10000):
                chunk_list.append(chunk)
            self.df = pd.concat(chunk_list, ignore_index=True)
            self.logger.info(f"Loaded {len(self.df)} rows using chunked approach")
            return self.df
        except Exception as e:
            self.logger.error(f"Failed to load data: {str(e)}")
            raise

    def inspect_data_types(self) -> Dict:
        if self.df is None:
            raise ValueError("No data loaded. Call load_data() first.")

        inspection = {
            'total_rows': len(self.df),
            'total_columns': len(self.df.columns),
            'data_types': self.df.dtypes.to_dict(),
            'memory_usage': self.df.memory_usage(deep=True).sum(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'missing_percentage': (self.df.isnull().sum() / len(self.df) * 100).to_dict()
        }

        self.logger.info("Data inspection completed")
        self.logger.info(f"Total rows: {inspection['total_rows']}")
        self.logger.info(f"Total columns: {inspection['total_columns']}")

        high_missing = {col: pct for col, pct in inspection['missing_percentage'].items() if pct > 20}
        if high_missing:
            self.logger.warning(f"Columns with >20% missing values: {high_missing}")

        return inspection

    def check_1h_2h_columns(self) -> Dict:
        if self.df is None:
            raise ValueError("No data loaded. Call load_data() first.")

        patterns_1h = ['1H', 'first_half', 'first-half', 'half1', 'ht', 'half_time']
        patterns_2h = ['2H', 'second_half', 'second-half', 'half2', 'ft', 'full_time']

        columns_1h = []
        columns_2h = []
        potential_stats = []

        for col in self.df.columns:
            col_lower = col.lower()
            if any(pattern in col_lower for pattern in patterns_1h):
                columns_1h.append(col)
            elif any(pattern in col_lower for pattern in patterns_2h):
                columns_2h.append(col)
            elif any(keyword in col_lower for keyword in ['goal', 'xg', 'shot', 'corner']):
                if 'home' in col_lower or 'away' in col_lower:
                    potential_stats.append(col)

        result = {
            'columns_1h_found': columns_1h,
            'columns_2h_found': columns_2h,
            'total_1h_columns': len(columns_1h),
            'total_2h_columns': len(columns_2h),
            'potential_stats_for_engineering': potential_stats,
            'needs_engineering': False,
            'engineering_recommendations': []
        }

        self.logger.info(f"1H columns found: {columns_1h}")
        self.logger.info(f"2H columns found: {columns_2h}")

        if not columns_1h and not columns_2h and potential_stats:
            self.logger.warning("No explicit 1H/2H columns found but potential stats detected.")
            result['needs_engineering'] = True

        return result

    def engineer_1h_2h_features(self, analysis_result: Dict) -> Dict:
        if self.df is None:
            raise ValueError("No data loaded. Call load_data() first.")

        result = {'features_created': [], 'features_skipped': [], 'engineering_notes': []}

        if not analysis_result['needs_engineering']:
            self.logger.info("No 1H/2H engineering needed - explicit columns found")
            return result

        return result

    def standardize_date_columns(self, missing_threshold: float = 20.0) -> Dict:
        if self.df is None:
            raise ValueError("No data loaded. Call load_data() first.")

        date_columns = [col for col in self.df.columns if 'date' in col.lower() or col.lower() == 'date']
        date_formats = ['%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y', '%d-%m-%Y', '%Y/%m/%d']

        result = {
            'date_columns_found': date_columns,
            'standardized_columns': [],
            'dropped_columns': [],
            'failed_columns': [],
            'missing_threshold_used': missing_threshold
        }

        for col in date_columns:
            try:
                missing_pct = (self.df[col].isnull().sum() / len(self.df)) * 100

                if missing_pct > missing_threshold:
                    result['dropped_columns'].append({'column': col, 'missing_percentage': missing_pct})
                    self.df.drop(columns=[col], inplace=True)
                    continue

                standardized = pd.to_datetime(self.df[col], errors='coerce')
                success_rate = standardized.notna().sum() / len(self.df) * 100

                if success_rate > (100 - missing_threshold):
                    self.df[col] = standardized
                    result['standardized_columns'].append({'column': col, 'success_rate': success_rate})
                    self.logger.info(f"Standardized date column '{col}' ({success_rate:.1f}% success)")
                else:
                    result['failed_columns'].append({'column': col, 'success_rate': success_rate})

            except Exception as e:
                result['failed_columns'].append({'column': col, 'reason': str(e)})

        return result

    def standardize_team_names(self) -> Dict:
        if self.df is None:
            raise ValueError("No data loaded. Call load_data() first.")

        team_columns = [col for col in self.df.columns if 'team' in col.lower() or col.lower() in ['home', 'away']]
        result = {'team_columns_processed': [], 'total_changes': 0}

        for col in team_columns:
            if self.df[col].dtype == 'object':
                original_values = self.df[col].copy()
                self.df[col] = self.df[col].str.strip().str.title()
                changes = (original_values != self.df[col]).sum()
                result['total_changes'] += changes
                result['team_columns_processed'].append({'column': col, 'changes_made': changes})
                self.logger.info(f"Standardized team names in '{col}'")

        return result

    def handle_missing_values(self, strategy: Dict = None) -> Dict:
        if self.df is None:
            raise ValueError("No data loaded. Call load_data() first.")

        if strategy is None:
            strategy = {'numeric': 'median', 'categorical': 'mode'}

        result = {'missing_before': self.df.isnull().sum().sum(), 'missing_after': 0}

        for col in self.df.select_dtypes(include=[np.number]).columns:
            if self.df[col].isnull().sum() > 0:
                self.df[col].fillna(self.df[col].median(), inplace=True)

        for col in self.df.select_dtypes(include=['object']).columns:
            if self.df[col].isnull().sum() > 0:
                fill_val = self.df[col].mode().iloc[0] if not self.df[col].mode().empty else 'Unknown'
                self.df[col].fillna(fill_val, inplace=True)

        result['missing_after'] = self.df.isnull().sum().sum()
        self.logger.info(f"Missing values: {result['missing_before']} → {result['missing_after']}")
        return result

    def clean_data(self, missing_threshold: float = 20.0) -> Dict:
        self.logger.info("STARTING DATA CLEANING PIPELINE")
        self.load_data()
        inspection_results = self.inspect_data_types()
        h2h_analysis = self.check_1h_2h_columns()
        h2h_engineering = self.engineer_1h_2h_features(h2h_analysis)
        date_standardization = self.standardize_date_columns(missing_threshold)
        team_standardization = self.standardize_team_names()
        missing_handling = self.handle_missing_values()

        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        self.df.to_csv(self.output_path, index=False)

        return {
            'cleaning_summary': {
                'initial_rows': inspection_results['total_rows'],
                'final_rows': len(self.df),
                'final_columns': len(self.df.columns),
            },
            'output_path': self.output_path,
        }


class FeatureEngineer:
    """
    Advanced feature engineering class for football match prediction.
    Includes half-specific rolling features with proper shift(1) lag to prevent leakage.
    """

    def __init__(self, data_path: str = "data/processed/cleaned_data.csv"):
        self.data_path = data_path
        self.df = None
        self.features_created = []
        self.target_variable = None

        log_dir = "logs"
        os.makedirs(log_dir, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(f"{log_dir}/feature_engineering.log"),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def load_cleaned_data(self) -> pd.DataFrame:
        try:
            self.df = pd.read_csv(self.data_path)
            self.logger.info(f"Loaded cleaned data: {self.df.shape[0]} rows × {self.df.shape[1]} columns")
            return self.df
        except Exception as e:
            self.logger.error(f"Error loading cleaned data: {e}")
            raise

    def define_target_variable(self, target_type: str = "match_outcome") -> pd.Series:
        self.logger.info(f"Defining target variable: {target_type}")

        if target_type == "match_outcome":
            self.target_variable = np.where(
                self.df['full_time_home_goals'] > self.df['full_time_away_goals'], 2,
                np.where(self.df['full_time_home_goals'] == self.df['full_time_away_goals'], 1, 0)
            )
        elif target_type == "goals_difference":
            self.target_variable = self.df['full_time_home_goals'] - self.df['full_time_away_goals']
        elif target_type == "both_teams_score":
            self.target_variable = ((self.df['full_time_home_goals'] > 0) & (self.df['full_time_away_goals'] > 0)).astype(int)
        else:
            raise ValueError(f"Unknown target type: {target_type}")

        return pd.Series(self.target_variable, index=self.df.index)

    def _rolling_with_lag(self, df: pd.DataFrame, team_col: str, stat_col: str, window: int) -> pd.Series:
        """
        Rolling mean with shift(1) lag — each row only sees data from PRIOR matches.
        This is the correct way to compute rolling stats to avoid leakage.
        """
        result = pd.Series(index=df.index, dtype=float)

        for team in df[team_col].unique():
            mask = df[team_col] == team
            team_data = df[mask]
            # shift(1): exclude current match from its own rolling window
            rolling = team_data[stat_col].shift(1).rolling(window=window, min_periods=1).mean()
            result.loc[mask] = rolling.values

        return result

    def create_rolling_statistics(self, window_sizes=[3, 5, 10]) -> pd.DataFrame:
        """
        Rolling goals statistics per team with proper shift(1) lag.
        FIXED: Original version did not use shift(1) — this version does.
        """
        self.logger.info(f"Creating rolling statistics (with lag) for windows: {window_sizes}")

        df_sorted = self.df.sort_values('date').copy()
        rolling_features = pd.DataFrame(index=df_sorted.index)

        for window in window_sizes:
            for team_col, prefix, for_col, against_col in [
                ('hometeam', 'H', 'full_time_home_goals', 'full_time_away_goals'),
                ('awayteam', 'A', 'full_time_away_goals', 'full_time_home_goals'),
            ]:
                gf_col   = f"{prefix}_GoalsFor_MA{window}"
                ga_col   = f"{prefix}_GoalsAgainst_MA{window}"
                gd_col   = f"{prefix}_GoalDiff_MA{window}"

                rolling_features[gf_col] = self._rolling_with_lag(df_sorted, team_col, for_col, window)
                rolling_features[ga_col] = self._rolling_with_lag(df_sorted, team_col, against_col, window)
                rolling_features[gd_col] = rolling_features[gf_col] - rolling_features[ga_col]

                self.features_created.extend([gf_col, ga_col, gd_col])

        self.logger.info(f"Created {len(rolling_features.columns)} rolling statistics")
        return rolling_features

    def create_half_specific_features(self, window_sizes=[3, 5]) -> pd.DataFrame:
        """
        NEW: Rolling first-half and second-half goal features per team.
        Uses actual hthg / half_time_away_goals columns — no estimation.
        Uses shift(1) lag to prevent leakage.
        """
        self.logger.info("Creating half-specific rolling features (HT and SH)...")

        df_sorted = self.df.sort_values('date').copy()

        # Compute second-half goals
        df_sorted['home_sh_goals'] = df_sorted['full_time_home_goals'] - df_sorted['hthg']
        df_sorted['away_sh_goals'] = df_sorted['full_time_away_goals'] - df_sorted['half_time_away_goals']

        half_features = pd.DataFrame(index=df_sorted.index)

        configs = [
            # (team_col, prefix, ht_for_col,            ht_against_col,         sh_for_col,      sh_against_col)
            ('hometeam', 'H', 'hthg',                'half_time_away_goals', 'home_sh_goals', 'away_sh_goals'),
            ('awayteam', 'A', 'half_time_away_goals', 'hthg',                'away_sh_goals', 'home_sh_goals'),
        ]

        for window in window_sizes:
            for team_col, prefix, ht_for, ht_against, sh_for, sh_against in configs:

                # --- First half features ---
                ht_for_col     = f"{prefix}_HT_GoalsFor_MA{window}"
                ht_against_col = f"{prefix}_HT_GoalsAgainst_MA{window}"
                ht_ratio_col   = f"{prefix}_HT_GoalRatio_MA{window}"

                half_features[ht_for_col]     = self._rolling_with_lag(df_sorted, team_col, ht_for, window)
                half_features[ht_against_col] = self._rolling_with_lag(df_sorted, team_col, ht_against, window)

                # Ratio: fraction of goals scored in first half
                total_for = self._rolling_with_lag(df_sorted, team_col,
                    'full_time_home_goals' if prefix == 'H' else 'full_time_away_goals', window)
                half_features[ht_ratio_col] = (
                    half_features[ht_for_col] / total_for.replace(0, np.nan)
                ).fillna(0.45)  # default to historical average if no prior data

                # --- Second half features ---
                sh_for_col     = f"{prefix}_SH_GoalsFor_MA{window}"
                sh_against_col = f"{prefix}_SH_GoalsAgainst_MA{window}"
                sh_ratio_col   = f"{prefix}_SH_GoalRatio_MA{window}"

                half_features[sh_for_col]     = self._rolling_with_lag(df_sorted, team_col, sh_for, window)
                half_features[sh_against_col] = self._rolling_with_lag(df_sorted, team_col, sh_against, window)
                half_features[sh_ratio_col]   = (
                    half_features[sh_for_col] / total_for.replace(0, np.nan)
                ).fillna(0.55)

                self.features_created.extend([
                    ht_for_col, ht_against_col, ht_ratio_col,
                    sh_for_col, sh_against_col, sh_ratio_col,
                ])

        self.logger.info(f"Created {len(half_features.columns)} half-specific features")
        return half_features

    def create_form_indicators(self, form_windows=[3, 5]) -> pd.DataFrame:
        self.logger.info(f"Creating form indicators for windows: {form_windows}")

        form_features = pd.DataFrame(index=self.df.index)
        df_sorted = self.df.sort_values('date').copy()

        for window in form_windows:
            for team_col, prefix in [('hometeam', 'H'), ('awayteam', 'A')]:
                points_col = f"{prefix}_FormPoints_L{window}"
                wins_col   = f"{prefix}_FormWins_L{window}"

                form_features[points_col] = self._calculate_team_form(df_sorted, team_col, window, 'points')
                form_features[wins_col]   = self._calculate_team_form(df_sorted, team_col, window, 'wins')

                self.features_created.extend([points_col, wins_col])

        return form_features

    def _calculate_team_form(self, df: pd.DataFrame, team_col: str, window: int, metric: str) -> pd.Series:
        result = pd.Series(index=df.index, dtype=float)

        for team in df[team_col].unique():
            mask = df[team_col] == team
            team_data = df[mask].copy()

            if metric == 'points':
                if team_col == 'hometeam':
                    pts = np.where(team_data['full_time_home_goals'] > team_data['full_time_away_goals'], 3,
                          np.where(team_data['full_time_home_goals'] == team_data['full_time_away_goals'], 1, 0))
                else:
                    pts = np.where(team_data['full_time_away_goals'] > team_data['full_time_home_goals'], 3,
                          np.where(team_data['full_time_away_goals'] == team_data['full_time_home_goals'], 1, 0))
                series = pd.Series(pts).shift(1).rolling(window=window, min_periods=1).sum()
                result.loc[mask] = series.values

            elif metric == 'wins':
                if team_col == 'hometeam':
                    wins = (team_data['full_time_home_goals'] > team_data['full_time_away_goals']).astype(int)
                else:
                    wins = (team_data['full_time_away_goals'] > team_data['full_time_home_goals']).astype(int)
                series = wins.shift(1).rolling(window=window, min_periods=1).sum()
                result.loc[mask] = series.values

        return result

    def create_head_to_head_features(self) -> pd.DataFrame:
        self.logger.info("Creating head-to-head features")

        h2h_features = pd.DataFrame(index=self.df.index)

        self.df['match_pair'] = self.df.apply(
            lambda row: tuple(sorted([row['hometeam'], row['awayteam']])), axis=1
        )

        for idx, row in self.df.iterrows():
            home_team  = row['hometeam']
            match_date = row['date']

            h2h_matches = self.df[
                (self.df['match_pair'] == row['match_pair']) &
                (self.df['date'] < match_date)
            ]

            if len(h2h_matches) > 0:
                h2h_features.loc[idx, 'H2H_GoalsAvg'] = (
                    h2h_matches['full_time_home_goals'] + h2h_matches['full_time_away_goals']
                ).mean()

                home_wins = len(h2h_matches[h2h_matches['hometeam'] == home_team])
                h2h_features.loc[idx, 'H2H_HomeWinRate'] = home_wins / len(h2h_matches)

                goal_diffs = h2h_matches.apply(
                    lambda x: x['full_time_home_goals'] - x['full_time_away_goals']
                    if x['hometeam'] == home_team
                    else x['full_time_away_goals'] - x['full_time_home_goals'],
                    axis=1
                )
                h2h_features.loc[idx, 'H2H_GoalDiffAvg'] = goal_diffs.mean()
            else:
                h2h_features.loc[idx, 'H2H_GoalsAvg']     = 2.5
                h2h_features.loc[idx, 'H2H_HomeWinRate']   = 0.5
                h2h_features.loc[idx, 'H2H_GoalDiffAvg']   = 0.0

        self.features_created.extend(['H2H_GoalsAvg', 'H2H_HomeWinRate', 'H2H_GoalDiffAvg'])
        return h2h_features

    def create_league_features(self) -> pd.DataFrame:
        self.logger.info("Creating league features")

        league_features = pd.DataFrame(index=self.df.index)

        league_avg_goals = (
            self.df.groupby('date')['full_time_home_goals'].mean() +
            self.df.groupby('date')['full_time_away_goals'].mean()
        )
        league_features['League_AvgGoals'] = self.df['date'].map(league_avg_goals)

        league_home_wins = self.df.groupby('date').apply(
            lambda x: (x['full_time_home_goals'] > x['full_time_away_goals']).mean()
        )
        league_features['League_HomeWinRate'] = self.df['date'].map(league_home_wins)

        league_draws = self.df.groupby('date').apply(
            lambda x: (x['full_time_home_goals'] == x['full_time_away_goals']).mean()
        )
        league_features['League_DrawRate'] = self.df['date'].map(league_draws)

        self.features_created.extend(['League_AvgGoals', 'League_HomeWinRate', 'League_DrawRate'])
        return league_features

    def create_match_context_features(self) -> pd.DataFrame:
        self.logger.info("Creating match context features")

        context_features = pd.DataFrame(index=self.df.index)
        self.df['date'] = pd.to_datetime(self.df['date'])

        context_features['Match_DayOfWeek']  = self.df['date'].dt.dayofweek
        context_features['Match_Month']       = self.df['date'].dt.month
        context_features['Match_IsWeekend']   = (self.df['date'].dt.dayofweek >= 5).astype(int)

        season_start  = self.df['date'].min()
        season_end    = self.df['date'].max()
        season_length = (season_end - season_start).days

        context_features['Season_Progress'] = (
            (self.df['date'] - season_start).dt.days / season_length
        ).clip(0, 1)

        self.features_created.extend(['Match_DayOfWeek', 'Match_Month', 'Match_IsWeekend', 'Season_Progress'])
        return context_features

    def run_full_feature_engineering(self, target_type: str = "match_outcome") -> Dict:
        self.logger.info("STARTING FEATURE ENGINEERING PIPELINE")
        self.logger.info("=" * 60)

        self.load_cleaned_data()
        target = self.define_target_variable(target_type)

        feature_sets = {
            'rolling_stats':   self.create_rolling_statistics(),
            'half_specific':   self.create_half_specific_features(),   # NEW
            'form_indicators': self.create_form_indicators(),
            'head_to_head':    self.create_head_to_head_features(),
            'league_features': self.create_league_features(),
            'match_context':   self.create_match_context_features(),
        }

        all_features = pd.concat([self.df] + list(feature_sets.values()), axis=1)
        final_features = all_features.copy()
        final_features['Target'] = target

        output_path = "data/processed/engineered_features.csv"
        os.makedirs("data/processed", exist_ok=True)
        final_features.to_csv(output_path, index=False)

        results = {
            'original_shape':       self.df.shape,
            'final_shape':          final_features.shape,
            'features_created':     len(self.features_created),
            'feature_names':        self.features_created,
            'target_distribution':  target.value_counts().to_dict(),
            'output_path':          output_path,
            'feature_sets_created': {name: df.shape[1] for name, df in feature_sets.items()}
        }

        self.logger.info(f"Feature engineering complete!")
        self.logger.info(f"Created {len(self.features_created)} new features")
        self.logger.info(f"Final dataset: {final_features.shape[0]} rows × {final_features.shape[1]} columns")

        return results


if __name__ == "__main__":
    engineer = FeatureEngineer(
        data_path='/home/roberto/Desktop/football_model/data/processed/engineered_features_cleaned.csv'
    )
    results = engineer.run_full_feature_engineering(target_type="match_outcome")

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING SUMMARY")
    print("=" * 60)
    print(f"Original data:     {results['original_shape'][0]} rows × {results['original_shape'][1]} columns")
    print(f"Final features:    {results['final_shape'][0]} rows × {results['final_shape'][1]} columns")
    print(f"New features:      {results['features_created']}")
    print(f"Feature sets:      {results['feature_sets_created']}")
    print(f"Target dist:       {results['target_distribution']}")
    print(f"Saved to:          {results['output_path']}")