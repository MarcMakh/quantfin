import pandas as pd
import numpy as np
import itertools
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller


class StatArbEngine:

    def __init__(self, prices):
        self.prices = prices

    # --------------------------------
    # Engle-Granger Cointegration Test
    # --------------------------------
    def engle_granger(self, y, x):

        x = sm.add_constant(x)
        model = sm.OLS(y, x).fit()

        residuals = model.resid
        beta = model.params[1]

        adf_result = adfuller(residuals)
        p_value = adf_result[1]

        return beta, residuals, p_value

    # --------------------------------
    # Half-life Estimation
    # --------------------------------
    def half_life(self, spread):

        spread_lag = spread.shift(1)
        spread_ret = spread - spread_lag
        spread_lag = spread_lag.dropna()
        spread_ret = spread_ret.dropna()

        spread_lag = sm.add_constant(spread_lag)

        model = sm.OLS(spread_ret, spread_lag).fit()

        phi = model.params[1]

        half_life = -np.log(2) / phi

        return half_life

    # --------------------------------
    # OU Calibration
    # --------------------------------
    def calibrate_ou(self, spread):

        spread_lag = spread.shift(1).dropna()
        spread_now = spread.iloc[1:]

        spread_lag = sm.add_constant(spread_lag)

        model = sm.OLS(spread_now, spread_lag).fit()

        a = model.params[0]
        b = model.params[1]

        kappa = -np.log(b)
        mu = a / (1 - b)
        sigma = np.std(model.resid)

        return kappa, mu, sigma

    # --------------------------------
    # Scan All Pairs
    # --------------------------------
    def scan_pairs(self):

        pairs = list(itertools.combinations(self.prices.columns, 2))
        results = []

        for asset1, asset2 in pairs:

            y = self.prices[asset1]
            x = self.prices[asset2]

            beta, residuals, p_value = self.engle_granger(y, x)

            hl = self.half_life(residuals)

            kappa, mu, sigma = self.calibrate_ou(residuals)

            results.append({
                "Asset_Y": asset1,
                "Asset_X": asset2,
                "Beta": beta,
                "ADF_pvalue": p_value,
                "Half_Life": hl,
                "Kappa": kappa,
                "Sigma": sigma
            })

        df = pd.DataFrame(results)
        df = df.sort_values("ADF_pvalue").reset_index(drop=True)

        return df