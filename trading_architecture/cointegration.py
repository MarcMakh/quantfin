import itertools
import pandas as pd
import statsmodels.api as sm
from stat_cache import cached_coint as coint


class CointegrationScanner:

    def __init__(self, price_dataframe):
        self.prices = price_dataframe


    def run_cointegration_scan(self):

        tickers = self.prices.columns
        results = []

        for pair in itertools.combinations(tickers, 2):

            asset1 = pair[0]
            asset2 = pair[1]

            series1 = self.prices[asset1]
            series2 = self.prices[asset2]

            # Engle-Granger Cointegration Test
            score, pvalue, _ = coint(series1, series2)

            results.append({
                "Asset1": asset1,
                "Asset2": asset2,
                "p_value": pvalue,
                "score": score
            })

        results_df = pd.DataFrame(results)

        results_df = results_df.sort_values("p_value")

        return results_df