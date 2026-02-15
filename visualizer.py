#!/usr/bin/env python3
"""
Visualization module for AM2 model results
Creates comparison plots and analysis charts
"""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from pathlib import Path
import seaborn as sns
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('default')
sns.set_palette("husl")


class ResultsVisualizer:
    """
    Creates visualizations for AM2 model results and comparisons
    """
    
    def __init__(self, figsize: tuple = (16, 12), dpi: int = 300):
        """
        Initialize visualizer
        
        Parameters:
        -----------
        figsize : tuple
            Default figure size
        dpi : int
            DPI for saved figures
        """
        self.figsize = figsize
        self.dpi = dpi
        
        # Color scheme
        self.colors = {
            'am2': '#2E86C1',      # Blue
            'measured': '#E74C3C',  # Red
            'error': '#F39C12',     # Orange
            'success': '#27AE60',   # Green
            'warning': '#F1C40F',   # Yellow
            'secondary': '#8E44AD'  # Purple
        }
    
    def create_comprehensive_comparison(self, comparison_df: pd.DataFrame, 
                                      save_path: str | None = None) -> str:
        """
        Create comprehensive comparison plots
        
        Parameters:
        -----------
        comparison_df : pd.DataFrame
            Comparison data
        save_path : str, optional
            Path to save figure
            
        Returns:
        --------
        str
            Path to saved figure
        """
        fig = plt.figure(figsize=(20, 16))
        
        # Create grid layout
        gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
        
        # 1. Production Comparison (Main plot)
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(comparison_df['date'], comparison_df['measured_production'], 
                color=self.colors['measured'], linewidth=2, label='Measured Production', marker='o', markersize=3)
        ax1.plot(comparison_df['date'], comparison_df['am2_biogas_total'], 
                color=self.colors['am2'], linewidth=2, label='AM2 Predicted', marker='s', markersize=3)
        ax1.set_title('Production Comparison: Measured vs AM2 Model', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Production (Nm³/h)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Format x-axis
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
        ax1.xaxis.set_major_locator(mdates.DayLocator(interval=7))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
        
        # 2. Correlation Plot
        ax2 = fig.add_subplot(gs[0, 2])
        ax2.scatter(comparison_df['measured_production'], comparison_df['am2_biogas_total'], 
                   alpha=0.6, color=self.colors['am2'], s=30)
        
        # Perfect correlation line
        min_val = min(comparison_df['measured_production'].min(), comparison_df['am2_biogas_total'].min())
        max_val = max(comparison_df['measured_production'].max(), comparison_df['am2_biogas_total'].max())
        ax2.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, linewidth=1)
        
        # Calculate R²
        correlation = np.corrcoef(comparison_df['measured_production'], comparison_df['am2_biogas_total'])[0, 1]
        r_squared = correlation ** 2
        
        ax2.set_xlabel('Measured Production (Nm³/h)')
        ax2.set_ylabel('AM2 Predicted (Nm³/h)')
        ax2.set_title(f'Correlation Plot\nR² = {r_squared:.3f}')
        ax2.grid(True, alpha=0.3)
        
        # 3. Weight Input and S0_in
        ax3 = fig.add_subplot(gs[1, 0])
        ax3_twin = ax3.twinx()
        
        line1 = ax3.plot(comparison_df['date'], comparison_df['weight_kg'], 
                        color=self.colors['secondary'], linewidth=2, label='Weight Input (kg)')
        line2 = ax3_twin.plot(comparison_df['date'], comparison_df['s0_in_calculated'], 
                             color=self.colors['warning'], linewidth=2, label='S0_in (g COD/L)')
        
        ax3.set_ylabel('Weight (kg)', color=self.colors['secondary'])
        ax3_twin.set_ylabel('S0_in (g COD/L)', color=self.colors['warning'])
        ax3.set_title('Input Data: Weight → S0_in Conversion')
        ax3.grid(True, alpha=0.3)
        
        # Format x-axis
        ax3.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        
        # Combined legend
        lines = line1 + line2
        labels = [str(l.get_label()) for l in lines]
        ax3.legend(lines, labels, loc='upper left')
        
        # 4. Error Analysis
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.plot(comparison_df['date'], comparison_df['production_error_abs'], 
                color=self.colors['error'], linewidth=2, marker='o', markersize=2)
        ax4.set_title('Absolute Error Over Time')
        ax4.set_ylabel('Absolute Error (Nm³/h)')
        ax4.grid(True, alpha=0.3)
        
        # Format x-axis
        ax4.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
        plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45)
        
        # 5. Error Distribution
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.hist(comparison_df['production_error_rel'], bins=20, alpha=0.7, 
                color=self.colors['error'], edgecolor='black')
        ax5.set_title('Relative Error Distribution')
        ax5.set_xlabel('Relative Error (%)')
        ax5.set_ylabel('Frequency')
        ax5.grid(True, alpha=0.3)
        
        # 6. AM2 Internal States - Substrates
        ax6 = fig.add_subplot(gs[2, 0])
        ax6.plot(comparison_df['date'], comparison_df['am2_s0'], 
                color='#8E44AD', linewidth=2, label='S0 (Complex)')
        ax6.plot(comparison_df['date'], comparison_df['am2_s1'], 
                color='#D35400', linewidth=2, label='S1 (Soluble)')
        ax6.plot(comparison_df['date'], comparison_df['am2_s2'], 
                color='#C0392B', linewidth=2, label='S2 (VFA)')
        ax6.set_title('AM2 Substrate Concentrations')
        ax6.set_ylabel('Concentration (g COD/L)')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        # Format x-axis
        ax6.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
        plt.setp(ax6.xaxis.get_majorticklabels(), rotation=45)
        
        # 7. AM2 Internal States - Biomass
        ax7 = fig.add_subplot(gs[2, 1])
        ax7.plot(comparison_df['date'], comparison_df['am2_x1'], 
                color='#27AE60', linewidth=2, label='X1 (Acidogenic)')
        ax7.plot(comparison_df['date'], comparison_df['am2_x2'], 
                color='#F39C12', linewidth=2, label='X2 (Methanogenic)')
        ax7.set_title('AM2 Biomass Concentrations')
        ax7.set_ylabel('Concentration (g COD/L)')
        ax7.legend()
        ax7.grid(True, alpha=0.3)
        
        # Format x-axis
        ax7.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
        plt.setp(ax7.xaxis.get_majorticklabels(), rotation=45)
        
        # 8. CH4 Content and Flow
        ax8 = fig.add_subplot(gs[2, 2])
        ax8_twin = ax8.twinx()
        
        line1 = ax8.plot(comparison_df['date'], comparison_df['am2_ch4_percent'], 
                        color=self.colors['success'], linewidth=2, label='CH4 %')
        line2 = ax8_twin.plot(comparison_df['date'], comparison_df['am2_ch4_flow'], 
                             color=self.colors['am2'], linewidth=2, label='CH4 Flow')
        
        ax8.set_ylabel('CH4 Content (%)', color=self.colors['success'])
        ax8_twin.set_ylabel('CH4 Flow (Nm³/h)', color=self.colors['am2'])
        ax8.set_title('Methane Production Details')
        ax8.grid(True, alpha=0.3)
        
        # Format x-axis
        ax8.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
        plt.setp(ax8.xaxis.get_majorticklabels(), rotation=45)
        
        # Combined legend
        lines = line1 + line2
        labels = [str(l.get_label()) for l in lines]
        ax8.legend(lines, labels, loc='upper left')
        
        # 9. Statistics Summary Table
        ax9 = fig.add_subplot(gs[3, :])
        ax9.axis('off')
        
        # Calculate additional statistics
        mae = comparison_df['production_error_abs'].mean()
        rmse = np.sqrt((comparison_df['production_error_abs']**2).mean())
        mape = comparison_df['production_error_rel'].mean()
        max_error = comparison_df['production_error_abs'].max()
        
        # Production statistics
        measured_mean = comparison_df['measured_production'].mean()
        predicted_mean = comparison_df['am2_biogas_total'].mean()
        bias = predicted_mean - measured_mean
        
        # Create summary table
        stats_text = f"""
        SIMULATION SUMMARY STATISTICS
        ═══════════════════════════════════════════════════════════════════════════════════════
        📊 Period: {comparison_df['date'].min().strftime('%Y-%m-%d')} to {comparison_df['date'].max().strftime('%Y-%m-%d')} ({len(comparison_df)} days)
        
        📈 PRODUCTION COMPARISON:
            • Measured Average: {measured_mean:.2f} Nm³/h
            • AM2 Predicted Average: {predicted_mean:.2f} Nm³/h
            • Bias: {bias:.2f} Nm³/h ({bias/measured_mean*100:.1f}%)
        
        📉 ERROR METRICS:
            • MAE (Mean Absolute Error): {mae:.2f} Nm³/h
            • RMSE (Root Mean Square Error): {rmse:.2f} Nm³/h
            • MAPE (Mean Absolute Percentage Error): {mape:.1f}%
            • Maximum Error: {max_error:.2f} Nm³/h
            • Correlation (R²): {r_squared:.3f}
        
        ⚙️  INPUT STATISTICS:
            • Weight Range: {comparison_df['weight_kg'].min():.1f} - {comparison_df['weight_kg'].max():.1f} kg
            • S0_in Range: {comparison_df['s0_in_calculated'].min():.3f} - {comparison_df['s0_in_calculated'].max():.3f} g COD/L
            • CH4 Content: {comparison_df['am2_ch4_percent'].mean():.1f}% (avg)
        """
        
        ax9.text(0.05, 0.95, stats_text, transform=ax9.transAxes, fontfamily='monospace',
                verticalalignment='top', fontsize=10, bbox=dict(boxstyle="round,pad=0.3", 
                facecolor="lightgray", alpha=0.8))
        
        # Overall title
        fig.suptitle('AM2 Model Validation: Complete Analysis Report', 
                    fontsize=18, fontweight='bold', y=0.98)
        
        # Save figure
        if save_path is None:
            timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
            save_path = f"output/am2_comprehensive_analysis_{timestamp}.png"
        
        # Create output directory
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight', facecolor='white')
        print(f"📊 Comprehensive analysis saved: {save_path}")
        
        plt.show()
        return save_path
    
    def create_error_analysis_plot(self, comparison_df: pd.DataFrame, 
                                 save_path: str | None = None) -> str:
        """
        Create detailed error analysis plots
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Error vs Weight
        axes[0, 0].scatter(comparison_df['weight_kg'], comparison_df['production_error_abs'], 
                          alpha=0.6, color=self.colors['error'])
        axes[0, 0].set_xlabel('Weight Input (kg)')
        axes[0, 0].set_ylabel('Absolute Error (Nm³/h)')
        axes[0, 0].set_title('Error vs Weight Input')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Error vs Production Level
        axes[0, 1].scatter(comparison_df['measured_production'], comparison_df['production_error_abs'], 
                          alpha=0.6, color=self.colors['error'])
        axes[0, 1].set_xlabel('Measured Production (Nm³/h)')
        axes[0, 1].set_ylabel('Absolute Error (Nm³/h)')
        axes[0, 1].set_title('Error vs Production Level')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Rolling Error
        window = min(7, len(comparison_df) // 4)  # 7-day window or 1/4 of data
        rolling_mae = comparison_df['production_error_abs'].rolling(window=window, center=True).mean()
        axes[1, 0].plot(comparison_df['date'], rolling_mae, color=self.colors['error'], linewidth=2)
        axes[1, 0].set_xlabel('Date')
        axes[1, 0].set_ylabel(f'{window}-Day Rolling MAE')
        axes[1, 0].set_title('Error Trend Over Time')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
        plt.setp(axes[1, 0].xaxis.get_majorticklabels(), rotation=45)
        
        # 4. Residuals Analysis
        residuals = comparison_df['am2_biogas_total'] - comparison_df['measured_production']
        axes[1, 1].hist(residuals, bins=20, alpha=0.7, color=self.colors['error'], 
                       edgecolor='black')
        axes[1, 1].axvline(0, color='red', linestyle='--', linewidth=2)
        axes[1, 1].set_xlabel('Residuals (Predicted - Measured)')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Residuals Distribution')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
            save_path = f"output/am2_error_analysis_{timestamp}.png"
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        print(f"📊 Error analysis saved: {save_path}")
        
        plt.show()
        return save_path
    
    def create_advanced_comparison_plot(self, comparison_df: pd.DataFrame, 
                                      save_path: str | None = None) -> str:
        """
        Create advanced comparison plot with baseline and optimized results
        
        Parameters:
        -----------
        comparison_df : pd.DataFrame
            Comparison data with baseline and optimized results
        save_path : str, optional
            Path to save the plot
            
        Returns:
        --------
        str
            Path to saved plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Advanced AM2 Model Calibration Results', fontsize=16, fontweight='bold')
        
        # Plot 1: Time series comparison
        ax1 = axes[0, 0]
        ax1.plot(comparison_df['date'], comparison_df['measured_production'], 
                'k-', linewidth=2, label='Measured', alpha=0.8)
        
        if 'baseline_biogas_total' in comparison_df.columns:
            ax1.plot(comparison_df['date'], comparison_df['baseline_biogas_total'], 
                    'r--', linewidth=1.5, label='Baseline Model', alpha=0.7)
        
        if 'optimized_biogas_total' in comparison_df.columns:
            ax1.plot(comparison_df['date'], comparison_df['optimized_biogas_total'], 
                    'b-', linewidth=1.5, label='Optimized Model', alpha=0.8)
        elif 'am2_biogas_total' in comparison_df.columns:
            ax1.plot(comparison_df['date'], comparison_df['am2_biogas_total'], 
                    'b-', linewidth=1.5, label='AM2 Model', alpha=0.8)
        
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Biogas Production (Nm³/h)')
        ax1.set_title('Production Time Series Comparison')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.tick_params(axis='x', rotation=45)
        
        # Plot 2: Scatter plot comparison
        ax2 = axes[0, 1]
        
        # Baseline scatter (if available)
        if 'baseline_biogas_total' in comparison_df.columns:
            ax2.scatter(comparison_df['measured_production'], comparison_df['baseline_biogas_total'], 
                       alpha=0.6, color='red', s=30, label='Baseline')
        
        # Optimized scatter
        if 'optimized_biogas_total' in comparison_df.columns:
            predicted_col = 'optimized_biogas_total'
            color = 'blue'
            label = 'Optimized'
        else:
            predicted_col = 'am2_biogas_total'
            color = 'blue'
            label = 'AM2 Model'
            
        ax2.scatter(comparison_df['measured_production'], comparison_df[predicted_col], 
                   alpha=0.6, color=color, s=30, label=label)
        
        # Perfect prediction line
        min_val = min(comparison_df['measured_production'].min(), 
                     comparison_df[predicted_col].min())
        max_val = max(comparison_df['measured_production'].max(), 
                     comparison_df[predicted_col].max())
        ax2.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='Perfect Prediction')
        
        ax2.set_xlabel('Measured Production (Nm³/h)')
        ax2.set_ylabel('Predicted Production (Nm³/h)')
        ax2.set_title('Prediction Accuracy Comparison')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Error analysis
        ax3 = axes[1, 0]
        
        dates = comparison_df['date']
        
        if 'baseline_error_abs' in comparison_df.columns and 'optimized_error_abs' in comparison_df.columns:
            baseline_errors = comparison_df['baseline_error_abs']
            optimized_errors = comparison_df['optimized_error_abs']
            
            ax3.fill_between(dates, baseline_errors, alpha=0.3, color='red', label='Baseline Error')
            ax3.fill_between(dates, optimized_errors, alpha=0.3, color='blue', label='Optimized Error')
            ax3.plot(dates, baseline_errors, 'r-', alpha=0.7, linewidth=1)
            ax3.plot(dates, optimized_errors, 'b-', alpha=0.7, linewidth=1)
        else:
            # Use production error if available
            if 'production_error_abs' in comparison_df.columns:
                errors = comparison_df['production_error_abs']
                ax3.fill_between(dates, errors, alpha=0.3, color='blue', label='Prediction Error')
                ax3.plot(dates, errors, 'b-', alpha=0.7, linewidth=1)
        
        ax3.set_xlabel('Date')
        ax3.set_ylabel('Absolute Error (Nm³/h)')
        ax3.set_title('Error Analysis Over Time')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.tick_params(axis='x', rotation=45)
        
        # Plot 4: Performance metrics
        ax4 = axes[1, 1]
        
        # Calculate metrics
        measured = comparison_df['measured_production']
        
        if 'optimized_biogas_total' in comparison_df.columns:
            predicted = comparison_df['optimized_biogas_total']
        else:
            predicted = comparison_df['am2_biogas_total']
        
        rmse = np.sqrt(np.mean((predicted - measured)**2))
        mae = np.mean(np.abs(predicted - measured))
        mape = np.mean(np.abs((predicted - measured) / measured)) * 100
        r2 = np.corrcoef(predicted, measured)[0, 1]**2
        
        metrics = ['RMSE\n(Nm³/h)', 'MAE\n(Nm³/h)', 'MAPE\n(%)', 'R²']
        values = [rmse, mae, mape, r2]
        
        colors = ['#E74C3C', '#F39C12', '#9B59B6', '#27AE60']
        bars = ax4.bar(metrics, values, color=colors, alpha=0.7)
        
        ax4.set_ylabel('Values')
        ax4.set_title('Performance Metrics')
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.2f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save_path is None:
            timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
            save_path = f"output/advanced_comparison_{timestamp}.png"
        
        # Create output directory
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Advanced comparison saved: {save_path}")
        return save_path
    
    def create_optimization_comparison_plot(self, optimization_summary: pd.DataFrame, 
                                          save_path: str | None = None) -> str:
        """
        Create optimization method comparison plot
        
        Parameters:
        -----------
        optimization_summary : pd.DataFrame
            Summary of optimization results
        save_path : str, optional
            Path to save the plot
            
        Returns:
        --------
        str
            Path to saved plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('Optimization Methods Comparison', fontsize=14, fontweight='bold')
        
        # Plot 1: RMSE comparison
        methods = optimization_summary['method']
        rmse_values = optimization_summary['rmse']
        improvements = optimization_summary['improvement_percent']
        
        colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6'][:len(methods)]
        
        bars1 = ax1.bar(methods, rmse_values, color=colors, alpha=0.8)
        ax1.set_xlabel('Optimization Method')
        ax1.set_ylabel('RMSE (Nm³/h)')
        ax1.set_title('RMSE by Optimization Method')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3)
        
        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}', ha='center', va='bottom')
        
        # Plot 2: Improvement percentage
        bars2 = ax2.bar(methods, improvements, color=colors, alpha=0.8)
        ax2.set_xlabel('Optimization Method')
        ax2.set_ylabel('Improvement (%)')
        ax2.set_title('Improvement over Baseline')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)
        
        # Add value labels
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path is None:
            timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
            save_path = f"output/optimization_comparison_{timestamp}.png"
        
        # Create output directory
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Optimization comparison saved: {save_path}")
        return save_path
    
    def create_parameter_comparison_plot(self, params_df: pd.DataFrame, 
                                       save_path: str | None = None) -> str:
        """
        Create parameter comparison plot showing baseline vs optimized values
        
        Parameters:
        -----------
        params_df : pd.DataFrame
            Parameter comparison data
        save_path : str, optional
            Path to save the plot
            
        Returns:
        --------
        str
            Path to saved plot
        """
        # Filter out non-numeric parameters
        numeric_params = params_df[pd.to_numeric(params_df['baseline_value'], errors='coerce').notna()]
        
        if len(numeric_params) == 0:
            print("No numeric parameters to plot")
            return ""
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        param_names = numeric_params.index
        baseline_values = pd.to_numeric(numeric_params['baseline_value'])
        optimized_values = pd.to_numeric(numeric_params['optimized_value'])
        
        x = np.arange(len(param_names))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, baseline_values, width, label='Baseline', 
                      color='lightcoral', alpha=0.8)
        bars2 = ax.bar(x + width/2, optimized_values, width, label='Optimized', 
                      color='steelblue', alpha=0.8)
        
        ax.set_xlabel('Parameters')
        ax.set_ylabel('Parameter Values')
        ax.set_title('Parameter Values: Baseline vs Optimized')
        ax.set_xticks(x)
        ax.set_xticklabels(param_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        
        for bar in bars2:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        
        if save_path is None:
            timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
            save_path = f"output/parameter_comparison_{timestamp}.png"
        
        # Create output directory
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Parameter comparison saved: {save_path}")
        return save_path
