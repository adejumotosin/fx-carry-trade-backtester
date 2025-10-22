"""
Carry Trade Strategy Implementation
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple

class CarryTradeStrategy:
    """
    Implements FX carry trade strategy
    
    Strategy Logic:
    1. Calculate interest rate differentials for each pair
    2. Go long (buy) currency pairs with positive carry
    3. Position size based on volatility or equal weight
    4. Rebalance monthly
    """
    
    def __init__(self, 
                 rebalance_freq: str = 'M',
                 transaction_cost: float = 0.001,
                 position_sizing: str = 'equal',
                 leverage: float = 1.0):
        """
        Initialize strategy
        
        Args:
            rebalance_freq: Rebalancing frequency ('D', 'W', 'M', 'Q')
            transaction_cost: Transaction cost as fraction (0.001 = 10 bps)
            position_sizing: 'equal', 'volatility', or 'carry_weighted'
            leverage: Leverage multiplier (1.0 = no leverage)
        """
        self.rebalance_freq = rebalance_freq
        self.transaction_cost = transaction_cost
        self.position_sizing = position_sizing
        self.leverage = leverage
    
    def generate_signals(self, 
                        fx_data: pd.DataFrame,
                        rate_differentials: pd.DataFrame) -> pd.DataFrame:
        """
        Generate trading signals based on carry
        
        Args:
            fx_data: FX rates DataFrame
            rate_differentials: Interest rate differentials DataFrame
            
        Returns:
            DataFrame with signals (-1, 0, 1) for each pair
        """
        # Align data
        common_dates = fx_data.index.intersection(rate_differentials.index)
        fx_aligned = fx_data.loc[common_dates]
        rates_aligned = rate_differentials.loc[common_dates]
        
        # Generate signals: 1 if positive carry, -1 if negative, 0 if no position
        signals = pd.DataFrame(index=fx_aligned.index, columns=fx_aligned.columns)
        
        for pair in fx_aligned.columns:
            if pair in rates_aligned.columns:
                # Positive carry = long position
                signals[pair] = np.where(rates_aligned[pair] > 0, 1, -1)
            else:
                signals[pair] = 0
        
        return signals
    
    def calculate_positions(self,
                           signals: pd.DataFrame,
                           fx_data: pd.DataFrame,
                           rate_differentials: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate position weights for each currency pair
        
        Args:
            signals: Trading signals DataFrame
            fx_data: FX rates
            rate_differentials: Rate differentials
            
        Returns:
            DataFrame with position weights
        """
        positions = pd.DataFrame(index=signals.index, columns=signals.columns, dtype=float)
        
        if self.position_sizing == 'equal':
            # Equal weight across all positions
            for date in signals.index:
                active_positions = signals.loc[date] != 0
                n_positions = active_positions.sum()
                if n_positions > 0:
                    positions.loc[date] = signals.loc[date] / n_positions * self.leverage
                else:
                    positions.loc[date] = 0
                    
        elif self.position_sizing == 'volatility':
            # Inverse volatility weighting
            volatility = fx_data.pct_change().rolling(window=20).std()
            
            for date in signals.index:
                if date in volatility.index:
                    vols = volatility.loc[date]
                    # Inverse volatility weights
                    inv_vol = 1 / vols
                    inv_vol = inv_vol / inv_vol.sum()  # Normalize
                    positions.loc[date] = signals.loc[date] * inv_vol * self.leverage
                else:
                    positions.loc[date] = 0
                    
        elif self.position_sizing == 'carry_weighted':
            # Weight by magnitude of carry
            for date in signals.index:
                if date in rate_differentials.index:
                    carries = rate_differentials.loc[date].abs()
                    carry_weights = carries / carries.sum()  # Normalize
                    positions.loc[date] = signals.loc[date] * carry_weights * self.leverage
                else:
                    positions.loc[date] = 0
        
        return positions
    
    def calculate_returns(self,
                         positions: pd.DataFrame,
                         fx_data: pd.DataFrame,
                         rate_differentials: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Calculate strategy returns
        
        Args:
            positions: Position weights DataFrame
            fx_data: FX rates
            rate_differentials: Rate differentials
            
        Returns:
            Tuple of (returns DataFrame, portfolio returns Series)
        """
        # Calculate spot returns (FX price changes)
        spot_returns = fx_data.pct_change()
        
        # Align all data
        common_dates = positions.index.intersection(spot_returns.index).intersection(rate_differentials.index)
        positions = positions.loc[common_dates]
        spot_returns = spot_returns.loc[common_dates]
        rate_differentials = rate_differentials.loc[common_dates]
        
        # Calculate carry returns (daily fraction of annual rate differential)
        carry_returns = rate_differentials / 100 / 252  # Convert annual % to daily decimal
        
        # Total returns = carry + spot
        total_returns = pd.DataFrame(index=common_dates, columns=positions.columns)
        
        for pair in positions.columns:
            if pair in spot_returns.columns and pair in carry_returns.columns:
                # Position * (carry return + spot return)
                total_returns[pair] = positions[pair].shift(1) * (carry_returns[pair] + spot_returns[pair])
        
        # Calculate transaction costs on rebalancing
        position_changes = positions.diff().abs()
        
        # Resample to rebalancing frequency
        if self.rebalance_freq != 'D':
            rebalance_dates = positions.resample(self.rebalance_freq).last().index
            transaction_costs = position_changes.loc[rebalance_dates] * self.transaction_cost
            
            # Broadcast transaction costs to daily
            tc_daily = pd.DataFrame(0, index=positions.index, columns=positions.columns)
            tc_daily.loc[rebalance_dates] = transaction_costs
        else:
            tc_daily = position_changes * self.transaction_cost
        
        # Subtract transaction costs
        net_returns = total_returns - tc_daily
        
        # Portfolio returns (sum across pairs)
        portfolio_returns = net_returns.sum(axis=1)
        
        return net_returns, portfolio_returns
    
    def run_backtest(self,
                    fx_data: pd.DataFrame,
                    rate_differentials: pd.DataFrame) -> Dict:
        """
        Run complete backtest
        
        Args:
            fx_data: FX rates DataFrame
            rate_differentials: Interest rate differentials
            
        Returns:
            Dictionary with backtest results
        """
        # Generate signals
        signals = self.generate_signals(fx_data, rate_differentials)
        
        # Calculate positions
        positions = self.calculate_positions(signals, fx_data, rate_differentials)
        
        # Calculate returns
        pair_returns, portfolio_returns = self.calculate_returns(
            positions, fx_data, rate_differentials
        )
        
        # Calculate equity curve
        equity_curve = (1 + portfolio_returns).cumprod()
        
        return {
            'signals': signals,
            'positions': positions,
            'pair_returns': pair_returns,
            'portfolio_returns': portfolio_returns,
            'equity_curve': equity_curve,
            'fx_data': fx_data,
            'rate_differentials': rate_differentials
        }


class BuyAndHoldStrategy:
    """Simple buy-and-hold benchmark strategy"""
    
    def __init__(self, allocation: float = 1.0):
        """
        Args:
            allocation: Fraction of capital allocated (1.0 = 100%)
        """
        self.allocation = allocation
    
    def run_backtest(self, fx_data: pd.DataFrame) -> Dict:
        """
        Run buy-and-hold backtest
        
        Args:
            fx_data: FX rates DataFrame
            
        Returns:
            Dictionary with backtest results
        """
        # Equal weight across all pairs
        n_pairs = len(fx_data.columns)
        weight_per_pair = self.allocation / n_pairs
        
        # Calculate returns
        spot_returns = fx_data.pct_change()
        portfolio_returns = spot_returns.mean(axis=1) * self.allocation
        
        # Equity curve
        equity_curve = (1 + portfolio_returns).cumprod()
        
        return {
            'portfolio_returns': portfolio_returns,
            'equity_curve': equity_curve,
            'fx_data': fx_data
        }