"""
Performance Metrics Calculation
Complete implementation for FX Carry Trade Backtester
"""
import pandas as pd
import numpy as np
from typing import Dict, Optional, List, Tuple
from scipy import stats

class PerformanceMetrics:
    """Calculate comprehensive performance metrics for trading strategies"""
    
    @staticmethod
    def calculate_all_metrics(returns: pd.Series, 
                             equity_curve: pd.Series,
                             risk_free_rate: float = 0.02) -> Dict:
        """
        Calculate all performance metrics
        
        Args:
            returns: Daily returns series
            equity_curve: Cumulative equity curve
            risk_free_rate: Annual risk-free rate (default 2%)
            
        Returns:
            Dictionary of metrics
        """
        # Remove NaN values
        returns = returns.dropna()
        
        if len(returns) == 0:
            return PerformanceMetrics._empty_metrics()
        
        # Basic returns
        total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0] - 1) * 100
        
        # Annualized return
        n_years = len(returns) / 252
        if n_years > 0:
            annualized_return = ((equity_curve.iloc[-1] / equity_curve.iloc[0]) ** (1 / n_years) - 1) * 100
        else:
            annualized_return = 0
        
        # Volatility
        daily_vol = returns.std()
        annualized_vol = daily_vol * np.sqrt(252) * 100
        
        # Sharpe Ratio
        excess_returns = returns - (risk_free_rate / 252)
        sharpe_ratio = np.sqrt(252) * excess_returns.mean() / returns.std() if returns.std() > 0 else 0
        
        # Sortino Ratio (downside deviation)
        downside_returns = returns[returns < 0]
        downside_std = downside_returns.std() if len(downside_returns) > 0 else returns.std()
        sortino_ratio = np.sqrt(252) * excess_returns.mean() / downside_std if downside_std > 0 else 0
        
        # Maximum Drawdown
        running_max = equity_curve.expanding().max()
        drawdown = (equity_curve - running_max) / running_max
        max_drawdown = drawdown.min() * 100
        
        # Calmar Ratio
        calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        # Win Rate
        win_rate = (returns > 0).sum() / len(returns) * 100
        
        # Best/Worst Day
        best_day = returns.max() * 100
        worst_day = returns.min() * 100
        
        # Value at Risk (95%)
        var_95 = np.percentile(returns, 5) * 100
        
        # Conditional VaR (Expected Shortfall)
        cvar_95 = returns[returns <= np.percentile(returns, 5)].mean() * 100
        
        # Average Win/Loss
        winning_returns = returns[returns > 0]
        losing_returns = returns[returns < 0]
        avg_win = winning_returns.mean() * 100 if len(winning_returns) > 0 else 0
        avg_loss = losing_returns.mean() * 100 if len(losing_returns) > 0 else 0
        
        # Profit Factor
        total_wins = winning_returns.sum()
        total_losses = abs(losing_returns.sum())
        profit_factor = total_wins / total_losses if total_losses > 0 else np.inf
        
        # Additional metrics
        skewness = returns.skew()
        kurtosis = returns.kurtosis()
        
        # Information Ratio (vs zero benchmark)
        information_ratio = np.sqrt(252) * returns.mean() / returns.std() if returns.std() > 0 else 0
        
        # Recovery Factor
        recovery_factor = total_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        # Ulcer Index (measure of downside volatility)
        ulcer_index = np.sqrt(np.mean(drawdown ** 2)) * 100
        
        # Omega Ratio (probability weighted ratio of gains vs losses)
        threshold = 0
        gains = returns[returns > threshold].sum()
        losses = abs(returns[returns <= threshold].sum())
        omega_ratio = gains / losses if losses > 0 else np.inf
        
        # Longest winning/losing streak
        winning_streak = PerformanceMetrics._calculate_longest_streak(returns > 0)
        losing_streak = PerformanceMetrics._calculate_longest_streak(returns < 0)
        
        # Average drawdown duration (days)
        drawdown_duration = PerformanceMetrics._calculate_avg_drawdown_duration(drawdown)
        
        # Tail ratio (95th percentile / 5th percentile)
        tail_ratio = abs(np.percentile(returns, 95) / np.percentile(returns, 5)) if np.percentile(returns, 5) != 0 else 0
        
        return {
            # Core metrics
            'total_return': round(total_return, 2),
            'annualized_return': round(annualized_return, 2),
            'volatility': round(annualized_vol, 2),
            'sharpe_ratio': round(sharpe_ratio, 3),
            'sortino_ratio': round(sortino_ratio, 3),
            'max_drawdown': round(max_drawdown, 2),
            'calmar_ratio': round(calmar_ratio, 3),
            
            # Win/Loss metrics
            'win_rate': round(win_rate, 2),
            'best_day': round(best_day, 2),
            'worst_day': round(worst_day, 2),
            'avg_win': round(avg_win, 3),
            'avg_loss': round(avg_loss, 3),
            'profit_factor': round(profit_factor, 2) if profit_factor != np.inf else 999.99,
            
            # Risk metrics
            'var_95': round(var_95, 2),
            'cvar_95': round(cvar_95, 2),
            'ulcer_index': round(ulcer_index, 2),
            
            # Distribution metrics
            'skewness': round(skewness, 3),
            'kurtosis': round(kurtosis, 3),
            
            # Additional ratios
            'information_ratio': round(information_ratio, 3),
            'recovery_factor': round(recovery_factor, 2),
            'omega_ratio': round(omega_ratio, 2) if omega_ratio != np.inf else 999.99,
            'tail_ratio': round(tail_ratio, 2),
            
            # Count metrics
            'num_trades': len(returns),
            'num_wins': len(winning_returns),
            'num_losses': len(losing_returns),
            'winning_streak': winning_streak,
            'losing_streak': losing_streak,
            'avg_drawdown_duration': round(drawdown_duration, 1)
        }
    
    @staticmethod
    def _empty_metrics() -> Dict:
        """Return empty metrics dictionary"""
        return {
            'total_return': 0,
            'annualized_return': 0,
            'volatility': 0,
            'sharpe_ratio': 0,
            'sortino_ratio': 0,
            'max_drawdown': 0,
            'calmar_ratio': 0,
            'win_rate': 0,
            'best_day': 0,
            'worst_day': 0,
            'var_95': 0,
            'cvar_95': 0,
            'avg_win': 0,
            'avg_loss': 0,
            'profit_factor': 0,
            'skewness': 0,
            'kurtosis': 0,
            'information_ratio': 0,
            'recovery_factor': 0,
            'ulcer_index': 0,
            'omega_ratio': 0,
            'tail_ratio': 0,
            'num_trades': 0,
            'num_wins': 0,
            'num_losses': 0,
            'winning_streak': 0,
            'losing_streak': 0,
            'avg_drawdown_duration': 0
        }
    
    @staticmethod
    def _calculate_longest_streak(condition: pd.Series) -> int:
        """Calculate longest consecutive streak of True values"""
        if len(condition) == 0:
            return 0
        
        # Convert to numpy for efficient computation
        arr = condition.values.astype(int)
        
        # Find where streaks start and end
        diff = np.diff(np.concatenate([[0], arr, [0]]))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        
        if len(starts) == 0:
            return 0
        
        # Calculate lengths
        lengths = ends - starts
        return int(np.max(lengths))
    
    @staticmethod
    def _calculate_avg_drawdown_duration(drawdown: pd.Series) -> float:
        """Calculate average drawdown duration in days"""
        if len(drawdown) == 0:
            return 0
        
        # Find drawdown periods (where drawdown < 0)
        in_drawdown = drawdown < 0
        
        # Calculate duration of each drawdown period
        diff = np.diff(np.concatenate([[0], in_drawdown.values.astype(int), [0]]))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        
        if len(starts) == 0:
            return 0
        
        durations = ends - starts
        return float(np.mean(durations))
    
    @staticmethod
    def calculate_drawdown_series(equity_curve: pd.Series) -> pd.Series:
        """
        Calculate drawdown series
        
        Args:
            equity_curve: Cumulative equity curve
            
        Returns:
            Series with drawdown percentages
        """
        running_max = equity_curve.expanding().max()
        drawdown = (equity_curve - running_max) / running_max * 100
        return drawdown
    
    @staticmethod
    def calculate_rolling_sharpe(returns: pd.Series, 
                                 window: int = 252,
                                 risk_free_rate: float = 0.02) -> pd.Series:
        """
        Calculate rolling Sharpe ratio
        
        Args:
            returns: Daily returns series
            window: Rolling window size in days
            risk_free_rate: Annual risk-free rate
            
        Returns:
            Series with rolling Sharpe ratios
        """
        excess_returns = returns - (risk_free_rate / 252)
        rolling_mean = excess_returns.rolling(window=window).mean()
        rolling_std = returns.rolling(window=window).std()
        rolling_sharpe = np.sqrt(252) * rolling_mean / rolling_std
        return rolling_sharpe
    
    @staticmethod
    def calculate_rolling_volatility(returns: pd.Series,
                                    window: int = 20) -> pd.Series:
        """
        Calculate rolling volatility
        
        Args:
            returns: Daily returns series
            window: Rolling window size
            
        Returns:
            Series with annualized rolling volatility
        """
        return returns.rolling(window=window).std() * np.sqrt(252) * 100
    
    @staticmethod
    def calculate_monthly_returns(returns: pd.Series) -> pd.DataFrame:
        """
        Calculate monthly returns table
        
        Args:
            returns: Daily returns series
            
        Returns:
            DataFrame with monthly returns by year
        """
        # Resample to monthly and calculate returns
        monthly = returns.resample('M').apply(lambda x: (1 + x).prod() - 1) * 100
        
        if len(monthly) == 0:
            return pd.DataFrame()
        
        # Create pivot table
        monthly_df = pd.DataFrame({
            'Year': monthly.index.year,
            'Month': monthly.index.month,
            'Return': monthly.values
        })
        
        pivot = monthly_df.pivot(index='Year', columns='Month', values='Return')
        
        # Rename columns to month names
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        pivot.columns = [month_names[i-1] for i in pivot.columns]
        
        # Add annual return (compounded)
        annual_returns = []
        for year in pivot.index:
            year_returns = pivot.loc[year].dropna() / 100
            annual_return = ((1 + year_returns).prod() - 1) * 100
            annual_returns.append(annual_return)
        
        pivot['Annual'] = annual_returns
        
        return pivot.round(2)
    
    @staticmethod
    def calculate_yearly_returns(returns: pd.Series) -> pd.DataFrame:
        """
        Calculate yearly returns
        
        Args:
            returns: Daily returns series
            
        Returns:
            DataFrame with yearly statistics
        """
        yearly_stats = []
        
        for year in returns.index.year.unique():
            year_returns = returns[returns.index.year == year]
            year_equity = (1 + year_returns).cumprod()
            
            total_return = (year_equity.iloc[-1] - 1) * 100
            volatility = year_returns.std() * np.sqrt(252) * 100
            sharpe = (np.sqrt(252) * year_returns.mean() / year_returns.std()) if year_returns.std() > 0 else 0
            
            # Max drawdown for the year
            running_max = year_equity.expanding().max()
            drawdown = (year_equity - running_max) / running_max
            max_dd = drawdown.min() * 100
            
            yearly_stats.append({
                'Year': year,
                'Return (%)': round(total_return, 2),
                'Volatility (%)': round(volatility, 2),
                'Sharpe Ratio': round(sharpe, 3),
                'Max Drawdown (%)': round(max_dd, 2),
                'Win Rate (%)': round((year_returns > 0).sum() / len(year_returns) * 100, 2)
            })
        
        return pd.DataFrame(yearly_stats)
    
    @staticmethod
    def compare_strategies(results_dict: Dict[str, Dict]) -> pd.DataFrame:
        """
        Compare multiple strategies
        
        Args:
            results_dict: Dictionary of strategy name -> results dict
            
        Returns:
            DataFrame comparing key metrics
        """
        comparison = []
        
        for name, results in results_dict.items():
            returns = results['portfolio_returns']
            equity = results['equity_curve']
            metrics = PerformanceMetrics.calculate_all_metrics(returns, equity)
            
            comparison.append({
                'Strategy': name,
                'Total Return (%)': metrics['total_return'],
                'Annual Return (%)': metrics['annualized_return'],
                'Volatility (%)': metrics['volatility'],
                'Sharpe Ratio': metrics['sharpe_ratio'],
                'Sortino Ratio': metrics['sortino_ratio'],
                'Max Drawdown (%)': metrics['max_drawdown'],
                'Calmar Ratio': metrics['calmar_ratio'],
                'Win Rate (%)': metrics['win_rate'],
                'Profit Factor': metrics['profit_factor']
            })
        
        return pd.DataFrame(comparison)
    
    @staticmethod
    def calculate_correlation_matrix(returns_dict: Dict[str, pd.Series]) -> pd.DataFrame:
        """
        Calculate correlation matrix between multiple strategies/pairs
        
        Args:
            returns_dict: Dictionary of name -> returns series
            
        Returns:
            Correlation matrix DataFrame
        """
        returns_df = pd.DataFrame(returns_dict)
        return returns_df.corr()
    
    @staticmethod
    def calculate_risk_metrics(returns: pd.Series,
                               equity_curve: pd.Series,
                               confidence_level: float = 0.95) -> Dict:
        """
        Calculate detailed risk metrics
        
        Args:
            returns: Daily returns series
            equity_curve: Cumulative equity curve
            confidence_level: Confidence level for VaR/CVaR
            
        Returns:
            Dictionary of risk metrics
        """
        returns = returns.dropna()
        
        if len(returns) == 0:
            return {}
        
        # Value at Risk
        var = np.percentile(returns, (1 - confidence_level) * 100) * 100
        
        # Conditional VaR (Expected Shortfall)
        cvar = returns[returns <= np.percentile(returns, (1 - confidence_level) * 100)].mean() * 100
        
        # Drawdown metrics
        drawdown = PerformanceMetrics.calculate_drawdown_series(equity_curve) / 100
        max_dd = drawdown.min() * 100
        avg_dd = drawdown[drawdown < 0].mean() * 100 if (drawdown < 0).any() else 0
        
        # Downside deviation
        downside_returns = returns[returns < 0]
        downside_deviation = downside_returns.std() * np.sqrt(252) * 100 if len(downside_returns) > 0 else 0
        
        # Semi-deviation
        semi_deviation = returns[returns < returns.mean()].std() * np.sqrt(252) * 100
        
        # Ulcer Index
        ulcer_index = np.sqrt(np.mean(drawdown ** 2)) * 100
        
        # Maximum consecutive losses
        losing_streak = PerformanceMetrics._calculate_longest_streak(returns < 0)
        
        return {
            'var_95': round(var, 2),
            'cvar_95': round(cvar, 2),
            'max_drawdown': round(max_dd, 2),
            'average_drawdown': round(avg_dd, 2),
            'downside_deviation': round(downside_deviation, 2),
            'semi_deviation': round(semi_deviation, 2),
            'ulcer_index': round(ulcer_index, 2),
            'max_consecutive_losses': losing_streak
        }
    
    @staticmethod
    def calculate_distribution_metrics(returns: pd.Series) -> Dict:
        """
        Calculate distribution statistics
        
        Args:
            returns: Daily returns series
            
        Returns:
            Dictionary of distribution metrics
        """
        returns = returns.dropna()
        
        if len(returns) == 0:
            return {}
        
        # Basic statistics
        mean = returns.mean() * 252 * 100  # Annualized
        median = returns.median() * 252 * 100
        std = returns.std() * np.sqrt(252) * 100
        
        # Higher moments
        skewness = returns.skew()
        kurtosis = returns.kurtosis()
        
        # Percentiles
        percentiles = {
            '1%': np.percentile(returns, 1) * 100,
            '5%': np.percentile(returns, 5) * 100,
            '25%': np.percentile(returns, 25) * 100,
            '75%': np.percentile(returns, 75) * 100,
            '95%': np.percentile(returns, 95) * 100,
            '99%': np.percentile(returns, 99) * 100
        }
        
        # Jarque-Bera test for normality
        jb_stat, jb_pvalue = stats.jarque_bera(returns)
        is_normal = jb_pvalue > 0.05
        
        return {
            'mean_annual': round(mean, 2),
            'median_annual': round(median, 2),
            'std_annual': round(std, 2),
            'skewness': round(skewness, 3),
            'kurtosis': round(kurtosis, 3),
            'percentiles': {k: round(v, 3) for k, v in percentiles.items()},
            'jarque_bera_stat': round(jb_stat, 2),
            'jarque_bera_pvalue': round(jb_pvalue, 4),
            'is_normally_distributed': is_normal
        }
    
    @staticmethod
    def generate_performance_report(returns: pd.Series,
                                   equity_curve: pd.Series,
                                   risk_free_rate: float = 0.02,
                                   strategy_name: str = "Strategy") -> str:
        """
        Generate comprehensive text performance report
        
        Args:
            returns: Daily returns series
            equity_curve: Cumulative equity curve
            risk_free_rate: Annual risk-free rate
            strategy_name: Name of the strategy
            
        Returns:
            Formatted string report
        """
        metrics = PerformanceMetrics.calculate_all_metrics(returns, equity_curve, risk_free_rate)
        risk_metrics = PerformanceMetrics.calculate_risk_metrics(returns, equity_curve)
        dist_metrics = PerformanceMetrics.calculate_distribution_metrics(returns)
        
        report = f"""
{'='*70}
{strategy_name.center(70)}
PERFORMANCE REPORT
{'='*70}

RETURN METRICS
{'-'*70}
Total Return:                {metrics['total_return']:>12.2f}%
Annualized Return:           {metrics['annualized_return']:>12.2f}%
Volatility (Annual):         {metrics['volatility']:>12.2f}%

RISK-ADJUSTED RETURNS
{'-'*70}
Sharpe Ratio:                {metrics['sharpe_ratio']:>12.3f}
Sortino Ratio:               {metrics['sortino_ratio']:>12.3f}
Calmar Ratio:                {metrics['calmar_ratio']:>12.3f}
Information Ratio:           {metrics['information_ratio']:>12.3f}
Omega Ratio:                 {metrics['omega_ratio']:>12.2f}

RISK METRICS
{'-'*70}
Maximum Drawdown:            {metrics['max_drawdown']:>12.2f}%
Average Drawdown:            {risk_metrics.get('average_drawdown', 0):>12.2f}%
Ulcer Index:                 {metrics['ulcer_index']:>12.2f}
Value at Risk (95%):         {metrics['var_95']:>12.2f}%
Conditional VaR (95%):       {metrics['cvar_95']:>12.2f}%

WIN/LOSS ANALYSIS
{'-'*70}
Win Rate:                    {metrics['win_rate']:>12.2f}%
Profit Factor:               {metrics['profit_factor']:>12.2f}
Average Win:                 {metrics['avg_win']:>12.3f}%
Average Loss:                {metrics['avg_loss']:>12.3f}%
Best Day:                    {metrics['best_day']:>12.2f}%
Worst Day:                   {metrics['worst_day']:>12.2f}%

STREAK ANALYSIS
{'-'*70}
Longest Winning Streak:     {metrics['winning_streak']:>12} days
Longest Losing Streak:      {metrics['losing_streak']:>12} days
Avg Drawdown Duration:      {metrics['avg_drawdown_duration']:>12.1f} days

DISTRIBUTION STATISTICS
{'-'*70}
Skewness:                    {metrics['skewness']:>12.3f}
Kurtosis:                    {metrics['kurtosis']:>12.3f}
Tail Ratio:                  {metrics['tail_ratio']:>12.2f}
Normally Distributed:        {str(dist_metrics.get('is_normally_distributed', 'N/A')):>12}

TRADE STATISTICS
{'-'*70}
Total Trades:                {metrics['num_trades']:>12}
Winning Trades:              {metrics['num_wins']:>12}
Losing Trades:               {metrics['num_losses']:>12}

{'='*70}
Report generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*70}
"""
        return report


# Convenience functions for quick access
def quick_metrics(returns: pd.Series, equity_curve: pd.Series) -> Dict:
    """Quick access to calculate all metrics"""
    return PerformanceMetrics.calculate_all_metrics(returns, equity_curve)

def print_report(returns: pd.Series, equity_curve: pd.Series, strategy_name: str = "Strategy"):
    """Print performance report to console"""
    report = PerformanceMetrics.generate_performance_report(returns, equity_curve, strategy_name=strategy_name)
    print(report)