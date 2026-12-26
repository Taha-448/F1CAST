# scripts/engineer.py
import os
import sys
import pandas as pd
import numpy as np

# Allow importing metadata whether running directly from scripts/ or from workspace root
try:
    from metadata import get_circuit_metadata
except ImportError:
    from scripts.metadata import get_circuit_metadata

def build_features(raw_path='data/raw/pro_f1_raw.parquet', output_path='data/engineered/pro_f1_engineered.parquet'):
    if not os.path.exists(raw_path):
        print(f"Error: {raw_path} not found. Please run ingestor.py first.")
        return None
        
    df = pd.read_parquet(raw_path)
    df['FinishPos'] = pd.to_numeric(df['FinishPos'], errors='coerce')
    
    # Label Era
    def get_era(year):
        if 2014 <= year <= 2016: return 'A'
        if 2017 <= year <= 2021: return 'B'
        if 2022 <= year <= 2025: return 'C'
        return 'D'
    df['Era'] = df['Season'].apply(get_era)

    # DNF & Rank Labels
    # DNF Logic: If not classified as Finished/Laps down, mark as 1.
    df['is_DNF'] = df['Status'].apply(lambda x: 0 if 'Finished' in str(x) or 'Lap' in str(x) else 1)
    
    # Sort data chronologically, and within each race, sort by:
    # 1. is_DNF (0 first, 1 last)
    # 2. FinishPos (1 first)
    # 3. LapsCompleted (more laps first for DNFs)
    df = df.sort_values(
        ['Season', 'Round', 'is_DNF', 'FinishPos', 'LapsCompleted'],
        ascending=[True, True, True, True, False]
    )
    
    # Within each race (Season + Round), assign a sequential rank (1 to N)
    df['Rank'] = df.groupby(['Season', 'Round']).cumcount() + 1
    
    df['FinishPos'] = df['Rank']
    # Relevance Label: Higher is better, must be integer (0 or positive) for XGBRanker
    group_sizes = df.groupby(['Season', 'Round'])['Season'].transform('size')
    df['RelevanceLabel'] = (group_sizes - df['Rank']).astype(int)
    
    # Rolling Form (Grouped by Driver and Team)
    df['DriverForm'] = df.groupby('Driver')['FinishPos'].transform(lambda x: x.shift(1).rolling(5).mean())
    keys = ['Season', 'Round', 'Team']
    teams = df.groupby(keys, as_index=False).agg(
        team_finish=('Rank', 'mean'), team_dnf=('is_DNF', 'mean'))
    for col, source, default in [('TeamForm', 'team_finish', 10.5), ('Team_DNF_Rate', 'team_dnf', .1)]:
        teams[col] = teams.groupby('Team')[source].transform(
            lambda x: x.shift().rolling(5, min_periods=1).mean()).fillna(default)
    df = df.merge(teams[keys + ['TeamForm', 'Team_DNF_Rate']], on=keys, validate='many_to_one')
    df['DriverForm'] = df['DriverForm'].fillna(10.5)
    df = df.sort_values(['Season', 'Round', 'Driver']).reset_index(drop=True)

    # Metadata Merge using name normalization
    meta_df = df['Circuit'].apply(get_circuit_metadata).apply(pd.Series)
    df = pd.concat([df, meta_df], axis=1)

    # Sample Weighting (Recency decay)
    # Most recent races have weight 1.0, older races decay toward 0.1
    max_year = df['Season'].max()
    df['SampleWeight'] = 1 / (1 + (max_year - df['Season']))

    # Encoding
    df['Track_Cat_Code'] = df['cat'].astype('category').cat.codes
    df['Team_Code'] = df['Team'].astype('category').cat.codes
    df['Era_Code'] = df['Era'].map({'A':0, 'B':1, 'C':2, 'D':3})

    # Fill any other potential NaNs (e.g. GridPosition) and safety check
    df['GridPosition'] = df['GridPosition'].replace(0, np.nan).fillna(22)
    for col in df.columns:
        if df[col].dtype == 'object' or not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna("")
        else:
            df[col] = df[col].fillna(0)
    
    engineered_dir = os.path.dirname(output_path)
    if engineered_dir:
        os.makedirs(engineered_dir, exist_ok=True)
    df.to_parquet(output_path, index=False)
    
    total_races = len(df.groupby(['Season', 'Round']))
    print(f"Successfully saved engineered features ({len(df)} rows across {total_races} races) to {output_path}")
    
    return {
        'rows': len(df),
        'total_races': total_races,
        'output_path': output_path
    }

if __name__ == "__main__":
    build_features()