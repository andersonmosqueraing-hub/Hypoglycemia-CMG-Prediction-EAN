import pandas as pd
import numpy as np
import math
import joblib
import os
from pathlib import Path
from joblib import Parallel, delayed

def _detect_event_vectorized(glucose_values, threshold, sampling_rate, target_duration=30):
    """Detects if at least one event exists in the sequence."""
    data_points_needed = math.ceil(target_duration / sampling_rate)
    values_below_threshold = glucose_values < threshold
    consecutive_counts = pd.Series(values_below_threshold).rolling(window=data_points_needed).sum()
    # Returns True if any window of consecutive points meets the duration requirement
    return (consecutive_counts >= data_points_needed).any()

def _process_patient(pid, p_data, threshold, days_week, sampling_rate, target_duration):
    sequences = []
    expected_readings = int(days_week * 24 * 60 // sampling_rate)
    p_data = p_data.sort_values('ts')
    p_dates = p_data['ts'].dt.date.values
    
    current_start = p_dates.min()
    max_date = p_dates.max()
    
    while current_start + pd.Timedelta(days=days_week * 2) < max_date:
        current_end = current_start + pd.Timedelta(days=days_week)
        next_end = current_end + pd.Timedelta(days=days_week)
        
        mask_x = (p_dates >= current_start) & (p_dates < current_end)
        mask_y = (p_dates >= current_end) & (p_dates < next_end)
        
        week_x = p_data[mask_x]
        week_y = p_data[mask_y]
        
        if len(week_x) >= (expected_readings * 0.7) and len(week_y) >= (expected_readings * 0.7):
            y_gl = week_y['gl'].values
            has_event = _detect_event_vectorized(y_gl, threshold, sampling_rate, target_duration)
            
            sequences.append({
                'patient': pid,
                'start': week_x['ts'].min(),
                'end': week_x['ts'].max(),
                'Y': has_event,
                'X': week_x['gl'].tolist(),
                'L': len(week_x)
            })
            
        current_start = current_end 
    return sequences


def get_sequences(data, threshold=54, days_week=7, sampling_rate=15, target_duration=30):

    
    # Pre-processing
    df = data[(data['gl'] >= 40) & (data['gl'] <= 400)].copy()
    df['ts'] = pd.to_datetime(df['ts'])
    
    # 3. Parallel Execution with adjusted backend settings
    # We use 'loky' (default) but ensure it doesn't try to track resources it can't delete
    try:
        results = Parallel(n_jobs=-1, backend="loky")(
            delayed(_process_patient)(pid, group, threshold, days_week, sampling_rate, target_duration)
            for pid, group in df.groupby('id')
        )
    except Exception as e:
        print(f"Parallel processing failed: {e}. Falling back to sequential processing...")
        # Fallback to single-core if Windows paths continue to error
        results = [
            _process_patient(pid, group, threshold, days_week, sampling_rate, target_duration)
            for pid, group in df.groupby('id')
        ]
    
    final_sequences = [item for sublist in results for item in sublist]
     
    return final_sequences

