import unittest
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


class DataTests(unittest.TestCase):
    def test_prediction_metrics(self):
        p = pd.read_csv(ROOT / 'results/2_4/peak_predictions.csv')
        expected = pd.read_csv(ROOT / 'results/2_4/test_metrics.csv').set_index('Модель')
        peaks = pd.read_csv(ROOT / 'results/2_4/peak_metrics.csv')
        self.assertEqual(len(p), 1750)
        self.assertFalse(p.duplicated(['airport_icao', 'date']).any())
        y = p['flight_movements'].to_numpy(float)
        for model, column, peak_model, peak_column in [
            ('Seasonal Naive', 'baseline_pred', 'Seasonal Naive', 'baseline_peak'),
            ('CatBoost A + Optuna', 'catboost_pred', 'CatBoost', 'catboost_peak'),
        ]:
            v = p[column].to_numpy(float)
            error = np.abs(y - v)
            smape = 100 * np.mean(np.divide(2 * error, np.abs(y) + np.abs(v), out=np.zeros_like(y), where=(np.abs(y) + np.abs(v)) != 0))
            for name, result in [('MAE', error.mean()), ('RMSE', np.sqrt(np.mean(error ** 2))), ('sMAPE (%)', smape)]:
                self.assertAlmostEqual(result, expected.loc[model, name], delta=0.0051)
            a = p['actual_peak'].astype(bool)
            b = p[peak_column].astype(bool)
            tp = (a & b).sum()
            row = peaks[(peaks['Аэропорт'] == 'Все аэропорты') & (peaks['Модель'] == peak_model)].iloc[0]
            self.assertAlmostEqual(tp / a.sum(), row['Recall'], delta=0.00051)
            self.assertAlmostEqual(tp / b.sum(), row['Precision'], delta=0.00051)
            self.assertAlmostEqual(2 * tp / (a.sum() + b.sum()), row['F1'], delta=0.00051)
        self.assertTrue((p['actual_peak'] == (p['flight_movements'] >= p['threshold'])).all())
        self.assertTrue((p['catboost_peak'] == (p['catboost_pred'] >= p['threshold'] * 0.98)).all())

    def test_rates_and_statistics(self):
        r = pd.read_csv(ROOT / 'results/2_4/rate_next_year_analysis.csv')
        self.assertEqual(len(r), 10)
        self.assertTrue((r['year'] == r['rate_year'] + 1).all())
        for period in ['q1', 'year']:
            actual = 100 * (r[f'mean_{period}'] / r[f'prev_mean_{period}'] - 1)
            np.testing.assert_allclose(actual, r[f'change_{period}_pct'], atol=0.01)
        s = pd.read_csv(ROOT / 'results/2_4/statistical_seasonality.csv')
        self.assertTrue((s[['p_месяц_BH', 'p_день_недели_BH']] < 0.05).all().all())
        o = pd.read_csv(ROOT / 'results/2_4/statistical_operational.csv')
        self.assertEqual(set(o.loc[o['p_BH'] < 0.05, 'Аэропорт']), {'LEMD', 'LFPG', 'LIRF'})

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'), 'PyArrow is not installed')
    def test_parquet_tables(self):
        sizes = {'fact_airport_day': 5379, 'fact_airport_month': 180, 'fact_airport_hour': 112446,
                 'fact_route_month': 55760, 'fact_operator_month': 19919, 'dim_airport': 5,
                 'policy_rates': 15, 'airports_reference': 745}
        for name, size in sizes.items():
            with self.subTest(table=name):
                frame = pd.read_parquet(ROOT / 'data/processed' / f'{name}.parquet')
                self.assertEqual(len(frame), size)
        day = pd.read_parquet(ROOT / 'data/processed/fact_airport_day.parquet')
        self.assertFalse(day.duplicated(['airport_icao', 'date']).any())
        self.assertEqual(int(day['flight_movements'].sum()), 2979441)
        self.assertTrue((day['arrivals'] + day['departures'] == day['flight_movements']).all())


if __name__ == '__main__':
    unittest.main()
