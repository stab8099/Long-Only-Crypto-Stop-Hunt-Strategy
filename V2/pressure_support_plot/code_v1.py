#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 791, 822
"""
Support and Resistance Profile Strategy
Based on 1-minute data peak/trough analysis.
This script identifies price peaks (resistance) and troughs (support),
calculates their weights based on duration, and plots them as a
support/resistance intensity profile overlapping the price chart.
It also exports the identified peaks and troughs to a CSV file.
"""

import pandas as pd
import numpy as np
import os
from typing import Dict, Tuple, List
import warnings
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MaxNLocator

warnings.filterwarnings('ignore')

class PriceBreakthroughStrategy:
    """
    Price Breakthrough Strategy Backtest Class.
    NOTE: For this task, only the data loading method 'load_data' is used.
    The backtesting logic is preserved but not executed.
    """
    
    def __init__(self, initial_capital: float = 10.0, position_size: float = 1.0):
        self.initial_capital = initial_capital
        self.position_size = position_size
        self.window_B = 20160
        self.window_S = 1440
        self.crit = 1.0
        self.position = 0
        self.entry_price = 0.0
        self.entry_time = None
        self.capital = initial_capital
        self.trades = []
        print(f"Strategy helper initialized.")


    def load_data(self, file_path: str, file_format: str = 'auto', start_date: str = None, end_date: str = None) -> pd.DataFrame:
        print(f"\nLoading data: {file_path}")
        if file_format == 'auto':
            if file_path.lower().endswith('.h5'):
                file_format = 'h5'
            elif file_path.lower().endswith('.csv'):
                file_format = 'csv'
            else:
                raise ValueError(f"Cannot auto-detect file format for: {file_path}")
        print(f"File format: {file_format.upper()}")
        if file_format == 'h5':
            df = pd.read_hdf(file_path)
        elif file_format == 'csv':
            df = pd.read_csv(file_path)
            timestamp_columns = ['timestamp', 'datetime', 'time', 'date', 'open_time']
            timestamp_col = None
            for col in timestamp_columns:
                if col in df.columns:
                    timestamp_col = col
                    break
            if timestamp_col is None:
                if len(df.columns) > 0:
                    timestamp_col = df.columns[0]
                    print(f"Using first column '{timestamp_col}' as timestamp")
                else:
                    raise ValueError("No timestamp column found in CSV file")
            df[timestamp_col] = pd.to_datetime(df[timestamp_col], unit='ms')
            df.set_index(timestamp_col, inplace=True)
        else:
            raise ValueError(f"Unsupported file format: {file_format}")
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        df.sort_index(inplace=True)
        df.columns = df.columns.str.lower()
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.fillna(method='ffill', inplace=True)
        df.dropna(inplace=True)
        print(f"Data loaded: {len(df)} records")
        if not df.empty:
            print(f"Date range: {df.index[0]} to {df.index[-1]}")
        if start_date:
            df = df[df.index >= start_date]
            print(f"Filtered data from {start_date}")
        if end_date:
            df = df[df.index <= end_date]
            print(f"Filtered data until {end_date}")
        if (start_date or end_date) and not df.empty:
            print(f"Final data range: {df.index[0]} to {df.index[-1]}")
            print(f"Final data length: {len(df)} records")
        return df

# --- NEW FUNCTION TO FIND PEAKS AND TROUGHS ---
def find_peaks_and_troughs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identifies peaks and troughs in the price data based on the specified definition
    and calculates their weights.

    Args:
        df (pd.DataFrame): DataFrame with 'high' and 'low' columns.

    Returns:
        pd.DataFrame: A DataFrame containing all identified events (peaks and troughs)
                      with their timestamp, type, price, and weight.
    """
    print("Finding peaks (resistance) and troughs (support)...")
    events = []
    highs = df['high']
    lows = df['low']
    n_records = len(df)

    # Iterate through each data point, excluding the very first and last
    for i in range(1, n_records - 1):
        # --- Peak (Resistance) Identification ---
        # A point is a potential peak if its high is greater than or equal to its neighbors
        is_potential_peak = highs.iloc[i] >= highs.iloc[i-1] and highs.iloc[i] >= highs.iloc[i+1]
        
        if is_potential_peak:
            # Check the minimal condition: at least one neighbor must be strictly lower
            if highs.iloc[i] > highs.iloc[i-1] or highs.iloc[i] > highs.iloc[i+1]:
                # Calculate m (left side duration)
                m = 0
                for j in range(i, 0, -1):
                    if highs.iloc[j] >= highs.iloc[j-1]:
                        m += 1
                    else:
                        break
                
                # Calculate n (right side duration)
                n = 0
                for j in range(i, n_records - 1):
                    if highs.iloc[j] >= highs.iloc[j+1]:
                        n += 1
                    else:
                        break
                
                # A valid peak must have a falling price on both sides (m>=1, n>=1)
                if m >= 1 and n >= 1:
                    weight = m + n
                    events.append({
                        'timestamp': df.index[i],
                        'type': 'peak',
                        'price': highs.iloc[i],
                        'weight': weight
                    })

        # --- Trough (Support) Identification ---
        # A point is a potential trough if its low is less than or equal to its neighbors
        is_potential_trough = lows.iloc[i] <= lows.iloc[i-1] and lows.iloc[i] <= lows.iloc[i+1]

        if is_potential_trough:
            # Check the minimal condition: at least one neighbor must be strictly higher
            if lows.iloc[i] < lows.iloc[i-1] or lows.iloc[i] < lows.iloc[i+1]:
                # Calculate m (left side duration)
                m = 0
                for j in range(i, 0, -1):
                    if lows.iloc[j] <= lows.iloc[j-1]:
                        m += 1
                    else:
                        break
                
                # Calculate n (right side duration)
                n = 0
                for j in range(i, n_records - 1):
                    if lows.iloc[j] <= lows.iloc[j+1]:
                        n += 1
                    else:
                        break
                
                # A valid trough must have a rising price on both sides (m>=1, n>=1)
                if m >= 1 and n >= 1:
                    weight = m + n
                    events.append({
                        'timestamp': df.index[i],
                        'type': 'trough',
                        'price': lows.iloc[i],
                        'weight': weight
                    })
    
    if not events:
        print("No peaks or troughs found.")
        return pd.DataFrame()
        
    events_df = pd.DataFrame(events)
    print(f"Found {len(events_df[events_df['type'] == 'peak'])} peaks and {len(events_df[events_df['type'] == 'trough'])} troughs.")
    return events_df

# --- REVISED FUNCTION FOR PLOTTING SUPPORT/RESISTANCE PROFILE ---
def plot_support_resistance_profile(df: pd.DataFrame, events_df: pd.DataFrame, symbol: str, profile_type: str, num_bins: int = 1000, save_path: str = None):
    """
    Calculates and plots the support or resistance profile overlapping the price chart.

    Args:
        df (pd.DataFrame): DataFrame with 'close', 'high', 'low' columns.
        events_df (pd.DataFrame): DataFrame with identified peaks or troughs.
        symbol (str): The name of the symbol for titles and labels.
        profile_type (str): 'Support' or 'Resistance'.
        num_bins (int): The number of price bins to create for the profile.
        save_path (str): Directory path to save the generated image. If None, image won't be saved.
    """
    if profile_type == 'Resistance':
        event_type_filter = 'peak'
        cmap_color = 'Reds'
        title_text = f'Price and Resistance Profile for {symbol}'
        label_text = 'Resistance Intensity (Sum of Weights)'
    elif profile_type == 'Support':
        event_type_filter = 'trough'
        cmap_color = 'Greens'
        title_text = f'Price and Support Profile for {symbol}'
        label_text = 'Support Intensity (Sum of Weights)'
    else:
        raise ValueError("profile_type must be 'Support' or 'Resistance'")

    print(f"\nGenerating {title_text} chart...")

    filtered_events = events_df[events_df['type'] == event_type_filter]

    if df.empty or filtered_events.empty:
        print(f"Data for {symbol} ({profile_type}) is insufficient for plotting. Skipping.")
        return

    # 1. Calculate profile data using event weights
    min_price = df['low'].min()
    max_price = df['high'].max()
    price_bins = np.linspace(min_price, max_price, num_bins + 1)
    
    intensity_by_price, _ = np.histogram(filtered_events['price'], bins=price_bins, weights=filtered_events['weight'])

    # 2. Create the main plot with black background
    fig, ax_price = plt.subplots(figsize=(20, 8))
    fig.patch.set_facecolor('black')
    ax_price.set_facecolor('black')
    fig.suptitle(title_text, fontsize=22, fontweight='bold', color='white')

    # 3. Plot the price chart
    ax_price.plot(df.index, df['close'], color='deepskyblue', linewidth=1.5, label='Close Price', zorder=10)
    ax_price.set_xlabel('Date', fontsize=12, color='white')
    ax_price.set_ylabel('Price (USDT)', fontsize=12, color='white')
    ax_price.grid(True, linestyle='--', alpha=0.3, color='white')
    ax_price.yaxis.set_major_locator(MaxNLocator(nbins=15))
    ax_price.tick_params(axis='y', labelsize=12, colors='white')
    ax_price.tick_params(axis='x', labelsize=12, colors='white')

    legend = ax_price.legend(loc='upper left', fontsize=12)
    legend.get_frame().set_facecolor('black')
    for text in legend.get_texts():
        text.set_color('white')

    # 4. Create color-filled intensity visualization
    normalized_intensity = intensity_by_price / (intensity_by_price.max() or 1.0)
    enhanced_intensity = np.power(normalized_intensity, 0.5)
    intensity_matrix = np.tile(enhanced_intensity.reshape(-1, 1), (1, 100))
    
    date_start = mdates.date2num(df.index[0])
    date_end = mdates.date2num(df.index[-1])
    im = ax_price.imshow(intensity_matrix, aspect='auto', 
                        cmap=cmap_color, alpha=0.7, zorder=0, interpolation='bilinear',
                        extent=[date_start, date_end, min_price, max_price])
    
    # Add colorbar
    colorbar = plt.colorbar(im, ax=ax_price, shrink=0.8, pad=0.02)
    colorbar.set_label(label_text, rotation=270, labelpad=20, fontsize=10, color='white')
    colorbar.ax.tick_params(colors='white')
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save the plot to file if save_path is provided
    if save_path:
        # Create filename based on symbol and profile type
        filename = f"{symbol}_{profile_type.lower()}_profile.png"
        full_save_path = os.path.join(save_path, filename)
        
        # Save with high DPI for better quality
        plt.savefig(full_save_path, dpi=300, bbox_inches='tight', 
                   facecolor='black', edgecolor='none')
        print(f"Chart saved to: {full_save_path}")
    
    plt.show()
    print(f"Chart for {symbol} ({profile_type}) displayed.")

def main():
    """Main function to load data and generate support/resistance plots."""
    print("Support/Resistance Profile Plotting System")
    print("="*50)

    # --- 请确保将此路径修改为您自己的文件路径 ---
    base_path = '/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V1/strategy_price_15m/20180_1440_1.0_15m_backtest/backtest_1m'
    output_path = '/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V2/pressure_support_plot/peak_btm_data' # 将CSV文件保存在指定目录
    
    symbol_configs = {
        'BTCUSDT': {
            'path': f"{base_path}/BTCUSDT_SPOT.h5",
            'format': 'h5'
        },
        'ETHUSDT': {
            'path': f"{base_path}/ETHUSDT_SPOT.h5",
            'format': 'h5'
        },
        'SOLUSDT': {
            'path': f"{base_path}/SOLUSDT_SPOT.h5",
            'format': 'h5'
        },
        'SUIUSDT': {
            'path': f"{base_path}/SUI_USDT_1m.csv",
            'format': 'csv'
        }
    }
    
    symbols = list(symbol_configs.keys())
    print(f"\nProcessing {len(symbols)} symbols for plotting: {', '.join(symbols)}")
    print("="*50)

    for i, symbol in enumerate(symbols, 1):
        print(f"\n[{i}/{len(symbols)}] Processing {symbol}...")
        print("-" * 40)
        
        try:
            data_loader = PriceBreakthroughStrategy()
            config = symbol_configs[symbol]
            data_path = config['path']
            file_format = config['format']
            
            if not os.path.exists(data_path):
                print(f"WARNING: File not found: {data_path}. Skipping {symbol}.")
                continue
            
            # 为了演示，可以截取部分数据以加快计算速度
            # df = data_loader.load_data(data_path, file_format=file_format, start_date='2023-10-01', end_date='2023-10-15')
            df = data_loader.load_data(data_path, file_format=file_format)
            
            if df.empty:
                print(f"WARNING: No data available for {symbol} after loading. Skipping.")
                continue

            # --- NEW: Find peaks/troughs and export to CSV ---
            events_df = find_peaks_and_troughs(df)
            
            if not events_df.empty:
                # Export to CSV
                csv_filename = os.path.join(output_path, f"{symbol}_support_resistance_events.csv")
                events_df.to_csv(csv_filename, index=False)
                print(f"Successfully exported peak and trough data to: {csv_filename}")

                # --- NEW: Generate two separate plots ---
                # 1. Resistance Profile Plot
                plot_support_resistance_profile(df, events_df, symbol, profile_type='Resistance', save_path=output_path)
                
                # 2. Support Profile Plot
                plot_support_resistance_profile(df, events_df, symbol, profile_type='Support', save_path=output_path)
            else:
                print(f"Skipping plot generation for {symbol} as no events were found.")

        except Exception as e:
            print(f"ERROR processing {symbol}: {str(e)}")
            continue
            
    print(f"\n{'='*50}")
    print("All symbols have been processed.")
    print(f"{'='*50}")

if __name__ == "__main__":
    main()