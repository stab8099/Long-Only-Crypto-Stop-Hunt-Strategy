#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 791, 822
"""
Price Breakthrough Strategy Backtest System
Based on 1-minute data with 1-minute signals
Enhanced to support both H5 and CSV file formats

MODIFIED TO:
Generate and plot Volume Profile charts for specified cryptocurrencies.
This visualization shows the historical price curve with an overlapping
volume profile and price scale ticks on the left Y-axis only.

"""

import pandas as pd
import numpy as np
import os
from typing import Dict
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
        print("Strategy helper initialized.")

    def load_data(self, file_path: str, file_format: str = 'auto',
                  start_date: str = None,
                  end_date: str = None) -> pd.DataFrame:
        print(f"\nLoading data: {file_path}")
        if file_format == 'auto':
            if file_path.lower().endswith('.h5'):
                file_format = 'h5'
            elif file_path.lower().endswith('.csv'):
                file_format = 'csv'
            else:
                raise ValueError(
                    f"Cannot auto-detect file format for: {file_path}"
                )
        print(f"File format: {file_format.upper()}")
        if file_format == 'h5':
            df = pd.read_hdf(file_path)
        elif file_format == 'csv':
            df = pd.read_csv(file_path)
            timestamp_columns = [
                'timestamp', 'datetime', 'time', 'date', 'open_time'
            ]
            timestamp_col = None
            for col in timestamp_columns:
                if col in df.columns:
                    timestamp_col = col
                    break
            if timestamp_col is None:
                if len(df.columns) > 0:
                    timestamp_col = df.columns[0]
                    print(
                        f"Using first column '{timestamp_col}' as timestamp"
                    )
                else:
                    raise ValueError(
                        "No timestamp column found in CSV file"
                    )
            df[timestamp_col] = pd.to_datetime(
                df[timestamp_col], unit='ms'
            )
            df.set_index(timestamp_col, inplace=True)
        else:
            raise ValueError(f"Unsupported file format: {file_format}")
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        df.sort_index(inplace=True)
        df.columns = df.columns.str.lower()
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        missing_columns = [
            col for col in required_columns if col not in df.columns
        ]
        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )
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

def export_volume_profile_csv(df: pd.DataFrame, symbol: str,
                               num_bins: int = 1000,
                               output_dir: str = '/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V2/cumulative_volume_plot/volume_data_v1'):
    """
    Export volume profile data to CSV file.
    
    Args:
        df (pd.DataFrame): DataFrame with OHLCV data
        symbol (str): Symbol name for file naming
        num_bins (int): Number of price bins for volume profile
        output_dir (str): Directory to save CSV files
    """
    print(f"Exporting volume profile CSV for {symbol}...")
    
    if df.empty or 'volume' not in df.columns or 'close' not in df.columns:
        print(f"Data for {symbol} is insufficient for CSV export. Skipping.")
        return
    
    try:
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Calculate volume profile data (same logic as plotting function)
        min_price = df['low'].min()
        max_price = df['high'].max()
        price_bins = np.linspace(min_price, max_price, num_bins + 1)
        volume_by_price, _ = np.histogram(
            df['close'], bins=price_bins, weights=df['volume']
        )
        
        # Create DataFrame for CSV export
        csv_data = pd.DataFrame({
            'price_range_start': price_bins[:-1],
            'price_range_end': price_bins[1:],
            'price_midpoint': (price_bins[:-1] + price_bins[1:]) / 2,
            'cumulative_volume': volume_by_price
        })
        
        # Round price values for better readability
        csv_data = csv_data.round({
            'price_range_start': 8,
            'price_range_end': 8,
            'price_midpoint': 8,
            'cumulative_volume': 2
        })
        
        # Sort by price_midpoint for logical ordering
        csv_data = csv_data.sort_values('price_midpoint')
        
        # Save to CSV
        csv_filename = f"{symbol}_volume_profile.csv"
        csv_path = os.path.join(output_dir, csv_filename)
        csv_data.to_csv(csv_path, index=False)
        
        print(f"Volume profile CSV saved: {csv_path}")
        print(f"CSV contains {len(csv_data)} price ranges")
        
    except Exception as e:
        print(f"Error exporting CSV for {symbol}: {str(e)}")


# --- REVISED FUNCTION FOR PLOTTING OVERLAPPING VOLUME PROFILE ---
def plot_volume_profile(df: pd.DataFrame, symbol: str,
                        num_bins: int = 1000,
                        output_dir: str = '/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V2/cumulative_volume_plot/volume_data_v1'):
    """
    Calculates and plots the volume profile overlapping the price chart.

    Args:
        df (pd.DataFrame): DataFrame with 'close', 'high', 'low', and 'volume'.
        symbol (str): The name of the symbol for titles and labels.
        num_bins (int): The number of price bins for the volume profile.
        output_dir (str): Directory to save the image file.
    """
    print(f"\nGenerating Overlapping Volume Profile chart for {symbol}...")

    if (df.empty or 'volume' not in df.columns or
            'close' not in df.columns):
        print(f"Data for {symbol} is insufficient for plotting. Skipping.")
        return

    # 1. Calculate volume profile data
    min_price = df['low'].min()
    max_price = df['high'].max()
    price_bins = np.linspace(min_price, max_price, num_bins + 1)
    volume_by_price, _ = np.histogram(
        df['close'], bins=price_bins, weights=df['volume']
    )

    # 2. Create the main plot with black background
    fig, ax_price = plt.subplots(figsize=(20, 8))
    fig.patch.set_facecolor('black')  # Set figure background to black
    ax_price.set_facecolor('black')   # Set axes background to black
    fig.suptitle(
        f'Price and Overlapping Volume Profile for {symbol}',
        fontsize=22, fontweight='bold', color='white'
    )

    # 3. Plot the price chart on the main axes with white text
    ax_price.plot(
        df.index, df['close'], color='deepskyblue', linewidth=1.5,
        label='Close Price', zorder=10
    )
    ax_price.set_xlabel('Date', fontsize=12, color='white')
    ax_price.set_ylabel('Price (USDT)', fontsize=12, color='white')
    ax_price.grid(
        True, linestyle='--', alpha=0.3, color='white'
    )
    
    # Make the Y-axis (price) ticks denser and set tick colors to white
    ax_price.yaxis.set_major_locator(MaxNLocator(nbins=15))
    
    # Update tick colors for black background
    ax_price.tick_params(axis='y', labelsize=12, colors='white')
    ax_price.tick_params(axis='x', labelsize=12, colors='white')

    # 4. Remove the last price line as requested
    # last_price = df['close'].iloc[-1]
    # ax_price.axhline(
    #     y=last_price, color='green', linestyle='--', linewidth=2,
    #     label=f'Last Price: {last_price:,.2f}', zorder=3
    # )

    # Set legend with white text for black background
    legend = ax_price.legend(loc='upper left', fontsize=12)
    legend.get_frame().set_facecolor('black')  # Black background for legend
    for text in legend.get_texts():
        text.set_color('white')  # White text in legend

    # 5. Create a second, shared-Y axes for the volume profile
    ax_vol = ax_price.twiny()

    # 6. Create color-filled volume visualization with transparent volumes
    # Normalize volume data for color mapping with better scaling
    normalized_volume = volume_by_price / volume_by_price.max()

    # Apply power scaling to enhance contrast between low and high volumes
    # This makes low volumes more transparent and high volumes more visible
    enhanced_volume = np.power(normalized_volume, 0.5)

    # Create a 2D array for color mapping across the entire price range
    # Each row represents a price level, filled with volume intensity
    volume_matrix = np.tile(enhanced_volume.reshape(-1, 1), (1, 100))

    # Create the color-filled background using imshow with 'hot' colormap
    # The 'hot' colormap transitions from black to bright colors
    date_start = mdates.date2num(df.index[0])
    date_end = mdates.date2num(df.index[-1])
    im = ax_price.imshow(
        volume_matrix, aspect='auto', cmap='hot', alpha=0.8, zorder=0,
        interpolation='bilinear',
        extent=[date_start, date_end, min_price, max_price]
    )

    # Add colorbar to show volume intensity scale with white text
    colorbar = plt.colorbar(im, ax=ax_price, shrink=0.8, pad=0.02)
    colorbar.set_label(
        'Cumulative Volume Intensity', rotation=270, labelpad=20,
        fontsize=10, color='white'
    )
    colorbar.ax.tick_params(colors='white')
    
    # Hide the volume axes (not needed for color-fill approach)
    ax_vol.set_visible(False)

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save the plot as image file
    image_filename = f"{symbol}_volume_profile.png"
    image_path = os.path.join(output_dir, image_filename)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(image_path, dpi=300, bbox_inches='tight', facecolor='black')
    plt.show()
    
    print(f"Chart for {symbol} saved to: {image_path}")

    # Export volume profile data to CSV
    export_volume_profile_csv(df, symbol, num_bins, output_dir)




def main():
    """Main function to load data and generate volume profile plots."""
    print("Volume Profile Plotting System")
    print("="*50)

    # Define output directory for all generated files (images and CSVs)
    output_directory = '/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/strategy-Stop_Hunt-V2/cumulative_volume_plot/volume_data_v1'

    base_path = (
        '/Users/liuqinyu/Desktop/crypto/CTA/CTA_BT/cta_bt/Crypto/'
        'strategy-Stop_Hunt-V1/strategy_price_15m/'
        '20180_1440_1.0_15m_backtest/backtest_1m'
    )
    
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
    print(
        f"\nProcessing {len(symbols)} symbols for plotting: "
        f"{', '.join(symbols)}"
    )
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
                print(
                    f"WARNING: File not found: {data_path}. "
                    f"Skipping {symbol}."
                )
                continue
            
            df = data_loader.load_data(
                data_path, file_format=file_format
            )  # , start_date='2023-01-01'

            if df.empty:
                print(
                    f"WARNING: No data available for {symbol} "
                    f"after loading. Skipping."
                )
                continue

            plot_volume_profile(df, symbol, output_dir=output_directory)

        except Exception as e:
            print(f"ERROR processing {symbol}: {str(e)}")
            continue

    print(f"\n{'='*50}")
    print("All symbols have been processed.")
    print(f"{'='*50}")




if __name__ == "__main__":
    main()