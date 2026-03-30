import pandas as pd
import numpy as np
import requests
import os
import logging
from datetime import datetime
import time

class FootballDataCollector:
    def __init__(self, data_dir='data/raw'):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(data_dir, 'data_collection.log')),
                logging.StreamHandler()
            ]
        )
    
    def standardize_columns(self, df):
        """Standardize column names across different data sources"""
        # Convert to lowercase and replace spaces with underscores
        df.columns = df.columns.str.lower().str.replace(' ', '_')
        
        # Common column name mappings
        column_mapping = {
            'home_team': 'home_team',
            'away_team': 'away_team',
            'fthg': 'full_time_home_goals',
            'ftag': 'full_time_away_goals',
            'htg': 'half_time_home_goals',
            'htag': 'half_time_away_goals',
            'ftr': 'full_time_result',
            'htr': 'half_time_result',
            'date': 'date',
            'time': 'time'
        }
        
        # Rename columns if they exist
        df = df.rename(columns={old: new for old, new in column_mapping.items() if old in df.columns})
        
        return df
    
    def collect_football_data_co_uk(self, leagues=['E0', 'D1', 'I1', 'SP1', 'F1'], start_year=2010):
        """
        Collect historical data from football-data.co.uk (15+ years)
        Leagues: E0=Premier League, D1=Bundesliga, I1=Serie A, SP1=La Liga, F1=Ligue 1
        """
        base_url = "https://www.football-data.co.uk/mmz4281/"
        
        current_year = datetime.now().year
        if datetime.now().month < 8:  # Before August, it's still previous season
            current_year -= 1
        
        all_data = []
        
        for league in leagues:
            print(f"\n📊 Collecting 15 years of data for {league}...")
            logging.info(f"Starting historical collection for league: {league}")
            
            league_data = []
            
            # Loop through all seasons from start_year to current
            for year in range(start_year, current_year + 1):
                season_str = f"{str(year)[2:]}{str(year+1)[2:]}"
                url = f"{base_url}{season_str}/{league}.csv"
                
                try:
                    df = pd.read_csv(url)
                    df = self.standardize_columns(df)
                    df['season'] = f"{year}/{year+1}"
                    df['league'] = league
                    
                    filename = f"football_data_{league}_{season_str}.csv"
                    df.to_csv(os.path.join(self.data_dir, filename), index=False)
                    
                    league_data.append(df)
                    logging.info(f"✓ Season {year}/{year+1}: {len(df)} matches")
                    print(f"  ✓ Season {year}/{year+1}: {len(df)} matches")
                    
                    time.sleep(0.5)  # Be respectful to the server
                    
                except Exception as e:
                    logging.warning(f"⚠ No data for {league} {year}/{year+1}: {e}")
                    print(f"  ⚠ No data for {league} {year}/{year+1}")
                    continue
            
            if league_data:
                combined_league_df = pd.concat(league_data, ignore_index=True)
                all_data.append(combined_league_df)
                print(f"📈 Total for {league}: {len(combined_league_df)} matches")
                logging.info(f"Completed {league}: {len(combined_league_df)} total matches")
            
            time.sleep(2)  # Longer delay between leagues
        
        if all_data:
            final_df = pd.concat(all_data, ignore_index=True)
            print(f"\n🎯 GRAND TOTAL: {len(final_df)} matches across all leagues and seasons")
            logging.info(f"Historical collection complete: {len(final_df)} total matches")
            return final_df
        
        return pd.DataFrame()
    
    def collect_understat_data(self, league_name='EPL', seasons=None):
        """Collect xG data from Understat (placeholder for now)"""
        print(f"\n📊 Collecting Understat data for {league_name}...")
        logging.info(f"Starting Understat collection for {league_name}")
        
        # This would require the understat package and async setup
        # For now, return empty DataFrame
        return pd.DataFrame()
    
    def collect_fbref_data(self, league_name='Premier-League', seasons=None):
        """Collect comprehensive stats from FBref (placeholder for now)"""
        print(f"\n📊 Collecting FBref data for {league_name}...")
        logging.info(f"Starting FBref collection for {league_name}")
        
        # This would require more advanced scraping
        # For now, return empty DataFrame
        return pd.DataFrame()
    
    def combine_data_sources(self):
        """Combine data from all sources into a unified dataset"""
        print("\n🔄 Combining all data sources...")
        logging.info("Starting data combination process")
        
        all_dataframes = []
        
        # Load all CSV files from data directory
        for filename in os.listdir(self.data_dir):
            if filename.endswith('.csv') and filename != 'combined_data.csv':
                try:
                    df = pd.read_csv(os.path.join(self.data_dir, filename))
                    all_dataframes.append(df)
                    print(f"✓ Loaded {filename}: {len(df)} rows")
                except Exception as e:
                    logging.error(f"Error loading {filename}: {e}")
        
        if all_dataframes:
            combined_df = pd.concat(all_dataframes, ignore_index=True)
            combined_df = combined_df.drop_duplicates()
            
            # Save combined dataset
            combined_path = os.path.join(self.data_dir, 'combined_data.csv')
            combined_df.to_csv(combined_path, index=False)
            
            print(f"\n✅ Combined dataset saved: {len(combined_df)} unique matches")
            logging.info(f"Data combination complete: {len(combined_df)} total matches")
            return combined_df
        
        print("⚠ No data files found to combine")
        return pd.DataFrame()
    
    def collect_all_data(self):
        """Main method to collect all data sources"""
        print("🚀 Starting comprehensive data collection...")
        logging.info("=== STARTING COMPREHENSIVE DATA COLLECTION ===")
        
        # Collect football-data.co.uk data (most reliable)
        football_data = self.collect_football_data_co_uk()
        
        # Collect Understat data (placeholder)
        understat_data = self.collect_understat_data()
        
        # Collect FBref data (placeholder)
        fbref_data = self.collect_fbref_data()
        
        # Combine all sources
        combined_data = self.combine_data_sources()
        
        print("\n✅ Data collection complete!")
        logging.info("=== DATA COLLECTION COMPLETE ===")
        
        return combined_data

# Usage example
if __name__ == "__main__":
    collector = FootballDataCollector()
    data = collector.collect_all_data()
    print(f"\nFinal dataset: {len(data)} matches")
