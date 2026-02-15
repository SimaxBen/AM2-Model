#!/usr/bin/env python3
"""
Data processor for AM2 model
Handles CSV weight data loading, S0_in conversion, and data preparation
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class DataProcessor:
    """
    Handles data loading and preprocessing for AM2 model
    """
    
    def __init__(self, reactor_volume: float = 7650000.0, dilution_rate: float = 0.1):
        """
        Initialize data processor
        
        Parameters:
        -----------
        reactor_volume : float
            Reactor volume in liters (V)
        dilution_rate : float
            Dilution rate in 1/day (D)
        """
        self.V = reactor_volume  # Volume [L]
        self.D = dilution_rate   # Dilution rate [1/d]
        self.Q = self.V * self.D  # Flow rate [L/d]
        
        print(f"📊 DataProcessor initialized:")
        print(f"   Volume (V): {self.V:,.0f} L")
        print(f"   Dilution rate (D): {self.D} 1/d")
        print(f"   Flow rate (Q): {self.Q:,.0f} L/d")
    
    def load_weight_data(self, csv_path: str) -> pd.DataFrame:
        """
        Load weight data from CSV file
        
        Parameters:
        -----------
        csv_path : str
            Path to CSV file containing weight data
            
        Returns:
        --------
        pd.DataFrame
            Loaded and cleaned weight data
        """
        try:
            df = pd.read_csv(csv_path)
            
            # Check required columns
            required_cols = ['day', 'Weight_Sum', 'Production']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            # Convert day to datetime
            df['day'] = pd.to_datetime(df['day'])
            
            # Clean data
            df = df.dropna(subset=required_cols)
            df = df.sort_values('day').reset_index(drop=True)
            
            print(f"✅ Weight data loaded: {len(df)} days")
            print(f"   Date range: {df['day'].min()} to {df['day'].max()}")
            print(f"   Weight range: {df['Weight_Sum'].min():.1f} to {df['Weight_Sum'].max():.1f}")
            
            return df
            
        except Exception as e:
            print(f"❌ Error loading weight data: {e}")
            raise
    
    def convert_weight_to_s0in(self, weight_kg: float) -> float:
        """
        Convert weight (kg) to S0_in concentration using:
        S0_in = mass * 1000 / Q
        
        Parameters:
        -----------
        weight_kg : float
            Weight in kg
            
        Returns:
        --------
        float
            S0_in concentration in g COD/L
        """
        if weight_kg <= 0:
            return 0.0
        
        # Convert kg to g, then divide by flow rate
        s0_in = (weight_kg * 1000) / self.Q
        
        return max(s0_in, 0.001)  # Minimum threshold
    
    def prepare_simulation_data(self, weight_df: pd.DataFrame) -> Tuple[List[Dict], List[str]]:
        """
        Prepare simulation inputs from weight data
        
        Parameters:
        -----------
        weight_df : pd.DataFrame
            Weight data DataFrame
            
        Returns:
        --------
        Tuple[List[Dict], List[str]]
            (inputs_series, date_strings)
        """
        inputs_series = []
        date_strings = []
        
        for idx, row in weight_df.iterrows():
            # Convert weight to S0_in
            s0_in = self.convert_weight_to_s0in(row['Weight_Sum'])
            
            # Create input dictionary
            input_dict = {
                'S0_in': s0_in,
                'original_weight': row['Weight_Sum'],
                'measured_production': row['Production']
            }
            
            inputs_series.append(input_dict)
            date_strings.append(row['day'].strftime('%Y-%m-%d'))
        
        print(f"✅ Simulation data prepared: {len(inputs_series)} days")
        print(f"   S0_in range: {min(inp['S0_in'] for inp in inputs_series):.3f} to {max(inp['S0_in'] for inp in inputs_series):.3f} g COD/L")
        
        return inputs_series, date_strings
    
    def create_comparison_dataframe(self, weight_df: pd.DataFrame, 
                                  am2_results: pd.DataFrame, 
                                  date_strings: List[str]) -> pd.DataFrame:
        """
        Create comparison DataFrame combining input data and AM2 results
        
        Parameters:
        -----------
        weight_df : pd.DataFrame
            Original weight data
        am2_results : pd.DataFrame
            AM2 simulation results
        date_strings : List[str]
            Date strings for alignment
            
        Returns:
        --------
        pd.DataFrame
            Combined comparison data
        """
        # Ensure we have the right number of rows
        n_days = min(len(weight_df), len(am2_results), len(date_strings))
        
        comparison_df = pd.DataFrame({
            # Date and input data
            'date': date_strings[:n_days],
            'weight_kg': weight_df['Weight_Sum'].iloc[:n_days].values,
            'measured_production': weight_df['Production'].iloc[:n_days].values,
            'measured_rm': weight_df['RM'].iloc[:n_days].values if 'RM' in weight_df.columns else [0]*n_days,
            
            # AM2 calculated inputs
            's0_in_calculated': [self.convert_weight_to_s0in(w) for w in weight_df['Weight_Sum'].iloc[:n_days]],
            
            # AM2 simulation results
            'am2_biogas_total': am2_results['biogas_total'].iloc[:n_days].values,
            'am2_ch4_flow': am2_results['CH4_flow'].iloc[:n_days].values,
            'am2_ch4_percent': am2_results['CH4_percent'].iloc[:n_days].values,
            'am2_s0': am2_results['S0'].iloc[:n_days].values,
            'am2_s1': am2_results['S1'].iloc[:n_days].values,
            'am2_s2': am2_results['S2'].iloc[:n_days].values,
            'am2_x1': am2_results['X1'].iloc[:n_days].values,
            'am2_x2': am2_results['X2'].iloc[:n_days].values,
            
            # Comparisons and errors
            'production_error_abs': np.abs(np.array(am2_results['biogas_total'].iloc[:n_days]) - np.array(weight_df['Production'].iloc[:n_days])),
            'production_error_rel': np.abs((np.array(am2_results['biogas_total'].iloc[:n_days]) - np.array(weight_df['Production'].iloc[:n_days])) / np.array(weight_df['Production'].iloc[:n_days])) * 100
        })
        
        # Convert date to datetime
        comparison_df['date'] = pd.to_datetime(comparison_df['date'])
        
        # Calculate statistics
        mae = comparison_df['production_error_abs'].mean()
        rmse = np.sqrt((comparison_df['production_error_abs']**2).mean())
        mape = comparison_df['production_error_rel'].mean()
        
        print(f"✅ Comparison DataFrame created: {len(comparison_df)} days")
        print(f"   Production MAE: {mae:.2f}")
        print(f"   Production RMSE: {rmse:.2f}")
        print(f"   Production MAPE: {mape:.2f}%")
        
        return comparison_df
    
    def save_results(self, comparison_df: pd.DataFrame, 
                    output_path: str | None = None) -> str:
        """
        Save comparison results to CSV
        
        Parameters:
        -----------
        comparison_df : pd.DataFrame
            Comparison data to save
        output_path : str, optional
            Output file path
            
        Returns:
        --------
        str
            Path to saved file
        """
        if output_path is None:
            timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
            output_path = f"output/am2_comparison_results_{timestamp}.csv"
        
        # Create output directory if needed
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save with formatting
        comparison_df.to_csv(output_path, index=False, float_format='%.6f')
        
        print(f"💾 Results saved to: {output_path}")
        return output_path
