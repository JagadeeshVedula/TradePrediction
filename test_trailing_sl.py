import sys
import unittest
import pandas as pd
import datetime
from zoneinfo import ZoneInfo
from unittest.mock import patch, MagicMock

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from config import (
    TOP_N_PREDICTIONS, PROFIT_TARGET_INR, STOP_LOSS_INR,
    TRAILING_SL_PUSH_INR, TRAILING_SL_STEP_INR, MIN_AI_CONFIDENCE_THRESHOLD,
    MAX_STOCK_PRICE, DEFAULT_INDIAN_TICKERS
)
from data_fetcher import evaluate_intraday_trade_1m, fetch_latest_ticker_features, FEATURE_COLUMNS
from reporter import generate_morning_report_markdown, generate_evening_report_markdown
from database import save_predictions, get_predictions_by_date, save_outcomes, get_outcomes_by_date
from ml_model import TechStockPredictor
from main import run_morning_mode, run_evening_mode, run_full_cycle_mode
from market_calendar import is_market_holiday, get_next_trading_day, format_market_holiday_message

class TestTrailingStopLossAndPipeline(unittest.TestCase):

    def test_top_n_is_2_and_threshold_90_and_max_500(self):
        """Verify Top 2 max picks, >=90% confidence threshold, < Rs. 500 filter, and +1 SL config."""
        self.assertEqual(TOP_N_PREDICTIONS, 2)
        self.assertEqual(MIN_AI_CONFIDENCE_THRESHOLD, 90.0)
        self.assertEqual(MAX_STOCK_PRICE, 500.0)
        self.assertEqual(PROFIT_TARGET_INR, 1.0)
        self.assertEqual(STOP_LOSS_INR, 1.0)
        self.assertEqual(TRAILING_SL_PUSH_INR, 1.0)
        self.assertEqual(TRAILING_SL_STEP_INR, 1.0)

    def test_plus_1_trailing_sl_user_example_88_to_89_to_90(self):
        """
        Verify exact user example:
        Buy @ 88, Initial SL @ 87, Initial Expected @ 89.
        When stock reaches 89 -> Expected becomes 90 and SL is pushed +1 to 88.
        When stock reaches 90 -> Expected becomes 91 and SL moves +1 to 89 (+1 profit locked).
        When price pulls back to 89 -> Exits at 89 (+1/share profit).
        """
        ist = ZoneInfo("Asia/Kolkata")
        target_date_str = "2026-12-05"
        timestamps = [
            datetime.datetime(2026, 12, 5, 10, 5, tzinfo=ist),   # Reaches 89 -> SL pushed 87->88, next expected=90
            datetime.datetime(2026, 12, 5, 10, 15, tzinfo=ist),  # Reaches 90 -> SL pushed 88->89, next expected=91
            datetime.datetime(2026, 12, 5, 10, 25, tzinfo=ist),  # Pulls back to 88.9 -> Hits trailing SL 89
            datetime.datetime(2026, 12, 5, 15, 29, tzinfo=ist),
        ]
        mock_df = pd.DataFrame({
            'Open':  [88.0, 89.2, 89.8, 86.0],
            'High':  [89.0, 90.0, 89.9, 86.5],
            'Low':   [87.8, 89.1, 88.8, 85.5],
            'Close': [89.0, 89.8, 88.9, 86.0]
        }, index=timestamps)

        with patch('data_fetcher.fetch_intraday_1m_data', return_value=mock_df):
            result = evaluate_intraday_trade_1m(
                ticker="TEST88.NS",
                entry_price=88.0,
                target_date_str=target_date_str
            )

        self.assertIn("TARGET_MET_TRAILING_STOP", result['exit_reason'])
        self.assertEqual(result['exit_price'], 89.0)
        self.assertEqual(result['pnl_per_share'], 1.0)
        self.assertEqual(result['exit_time'], "10:25")

        # Also test pullback immediately after hitting 89 (before reaching 90) exits at SL=88 (breakeven, NOT 87)
        timestamps_b = [
            datetime.datetime(2026, 12, 5, 10, 5, tzinfo=ist),   # Hits 89 -> SL moves 87->88
            datetime.datetime(2026, 12, 5, 10, 15, tzinfo=ist),  # Drops to 87.9 -> Exits at trailed SL 88
            datetime.datetime(2026, 12, 5, 15, 29, tzinfo=ist),
        ]
        mock_df_b = pd.DataFrame({
            'Open':  [88.0, 88.8, 86.0],
            'High':  [89.0, 88.9, 86.5],
            'Low':   [87.8, 87.9, 85.5],
            'Close': [88.9, 88.0, 86.0]
        }, index=timestamps_b)

        with patch('data_fetcher.fetch_intraday_1m_data', return_value=mock_df_b):
            result_b = evaluate_intraday_trade_1m(
                ticker="TEST88.NS",
                entry_price=88.0,
                target_date_str=target_date_str
            )

        self.assertIn("TARGET_MET_TRAILING_STOP", result_b['exit_reason'])
        self.assertEqual(result_b['exit_price'], 88.0)
        self.assertEqual(result_b['pnl_per_share'], 0.0)

    def test_trailing_stop_loss_profit_locked(self):
        """
        Verify that when a stock reaches target (+Rs 2), stop loss trails upward,
        and exiting on trailing stop loss locks in positive profit.
        """
        entry_price = 400.0
        target_date_str = "2026-11-04"
        ist = ZoneInfo("Asia/Kolkata")

        timestamps = [
            datetime.datetime(2026, 11, 4, 10, 5, tzinfo=ist),
            datetime.datetime(2026, 11, 4, 10, 15, tzinfo=ist),
            datetime.datetime(2026, 11, 4, 10, 30, tzinfo=ist),
            datetime.datetime(2026, 11, 4, 15, 29, tzinfo=ist),
        ]
        mock_df = pd.DataFrame({
            'Open': [400.0, 402.5, 403.8, 395.0],
            'High': [402.5, 404.0, 403.8, 396.0],
            'Low': [400.0, 402.0, 402.5, 394.0],
            'Close': [402.5, 403.8, 402.8, 395.0]
        }, index=timestamps)

        with patch('data_fetcher.fetch_intraday_1m_data', return_value=mock_df):
            result = evaluate_intraday_trade_1m(
                ticker="TEST.NS",
                entry_price=entry_price,
                target_date_str=target_date_str
            )

        self.assertIn("TARGET_MET_TRAILING_STOP", result['exit_reason'])
        self.assertEqual(result['exit_price'], 403.0)
        self.assertEqual(result['pnl_per_share'], 3.0)
        self.assertGreater(result['pnl_per_share'], 0)

    def test_pre_10am_target_tracked_for_trailing_sl(self):
        """
        Verify that if target is reached before 10:00 AM, trailing stop loss
        is active post-10:00 AM and does NOT trigger an initial stop loss loss.
        """
        entry_price = 400.0
        target_date_str = "2026-11-04"
        ist = ZoneInfo("Asia/Kolkata")

        timestamps = [
            datetime.datetime(2026, 11, 4, 9, 30, tzinfo=ist),
            datetime.datetime(2026, 11, 4, 10, 5, tzinfo=ist),
            datetime.datetime(2026, 11, 4, 15, 29, tzinfo=ist),
        ]
        mock_df = pd.DataFrame({
            'Open': [400.0, 402.0, 398.0],
            'High': [403.0, 402.0, 398.5],
            'Low': [399.8, 399.5, 397.0],
            'Close': [402.5, 400.0, 397.5]
        }, index=timestamps)

        with patch('data_fetcher.fetch_intraday_1m_data', return_value=mock_df):
            result = evaluate_intraday_trade_1m(
                ticker="TEST.NS",
                entry_price=entry_price,
                target_date_str=target_date_str
            )

        self.assertIn("TARGET_MET_TRAILING_STOP", result['exit_reason'])
        self.assertGreaterEqual(result['exit_price'], 401.0)
        self.assertGreater(result['pnl_per_share'], 0)

    def test_market_close_exit_does_not_wipe_trailed_profit(self):
        """
        Verify that if price hits target and never triggered trailing SL,
        at market close it cannot exit below the trailed stop loss.
        """
        entry_price = 400.0
        target_date_str = "2026-11-04"
        ist = ZoneInfo("Asia/Kolkata")

        timestamps = [
            datetime.datetime(2026, 11, 4, 10, 15, tzinfo=ist),
            datetime.datetime(2026, 11, 4, 15, 29, tzinfo=ist),
        ]
        mock_df = pd.DataFrame({
            'Open': [400.0, 402.0],
            'High': [402.5, 402.2],
            'Low': [401.5, 401.8],
            'Close': [402.2, 402.0]
        }, index=timestamps)

        with patch('data_fetcher.fetch_intraday_1m_data', return_value=mock_df):
            result = evaluate_intraday_trade_1m(
                ticker="TEST.NS",
                entry_price=entry_price,
                target_date_str=target_date_str
            )

        self.assertIn("TARGET_MET", result['exit_reason'])
        self.assertGreater(result['pnl_per_share'], 0)

    def test_retrain_evening_feedback_loop_preserves_live_tracker_outcomes(self):
        """
        Verify that retrain_evening_feedback_loop uses existing live outcomes
        and does not overwrite them with simulated close losses.
        """
        date_str = "2026-11-04"
        mock_predictions = [
            {
                'date': date_str,
                'ticker': 'TATASTEEL.NS',
                'rank': 1,
                'starting_price': 150.0,
                'expected_gain_pct': 2.5,
                'target_price': 152.0,
                'stop_loss': 149.0,
                'confidence_score': 96.0,
                'quantity': 166,
                'invested_amount': 24900.0
            },
            {
                'date': date_str,
                'ticker': 'BEL.NS',
                'rank': 2,
                'starting_price': 280.0,
                'expected_gain_pct': 2.2,
                'target_price': 282.0,
                'stop_loss': 279.0,
                'confidence_score': 95.5,
                'quantity': 89,
                'invested_amount': 24920.0
            }
        ]
        live_outcomes = [
            {
                'date': date_str,
                'ticker': 'TATASTEEL.NS',
                'starting_price': 150.0,
                'close_price': 149.5,
                'high_price': 153.0,
                'low_price': 149.0,
                'actual_gain_pct': 1.33,
                'max_gain_pct': 2.0,
                'status': 'TARGET_MET',
                'quantity': 166,
                'invested_amount': 24900.0,
                'exit_price': 152.0,
                'exit_reason': 'TARGET_MET_TRAILING_STOP (+₹2.00)',
                'exit_time': '11:45',
                'pnl_per_share': 2.0,
                'total_pnl': 332.0,
                'pnl_pct': 1.33
            },
            {
                'date': date_str,
                'ticker': 'BEL.NS',
                'starting_price': 280.0,
                'close_price': 279.0,
                'high_price': 283.0,
                'low_price': 278.5,
                'actual_gain_pct': 0.71,
                'max_gain_pct': 1.07,
                'status': 'TARGET_MET',
                'quantity': 89,
                'invested_amount': 24920.0,
                'exit_price': 282.0,
                'exit_reason': 'TARGET_MET_TRAILING_STOP (+₹2.00)',
                'exit_time': '13:10',
                'pnl_per_share': 2.0,
                'total_pnl': 178.0,
                'pnl_pct': 0.71
            }
        ]

        save_predictions(date_str, mock_predictions)
        save_outcomes(date_str, live_outcomes)

        predictor = TechStockPredictor()
        with patch.object(predictor, 'save_model'):
            with patch('ml_model.fetch_historical_training_dataset', return_value=(pd.DataFrame(), pd.Series())):
                summary = predictor.retrain_evening_feedback_loop(date_str, ['TATASTEEL.NS', 'BEL.NS'])

        outcomes = summary['outcomes']
        self.assertEqual(len(outcomes), 2)
        for o in outcomes:
            self.assertEqual(o['exit_price'], o['starting_price'] + 2.0)
            self.assertGreater(o['total_pnl'], 0)
            self.assertIn("TARGET_MET_TRAILING_STOP", o['exit_reason'])

    def test_gemini_analysis_uses_same_picked_stocks(self):
        """
        Verify that run_gemini_deep_analysis uses the stocks already picked
        and stored for the day, without picking different stocks.
        """
        from gemini_analyzer import run_gemini_deep_analysis
        date_str = "2026-11-04"
        mock_predictions = [
            {
                'date': date_str,
                'ticker': 'TATASTEEL.NS',
                'rank': 1,
                'starting_price': 150.0,
                'expected_gain_pct': 2.5,
                'target_price': 152.0,
                'stop_loss': 149.0,
                'confidence_score': 96.5,
                'selection_basis': 'Bullish breakout above 20 EMA with strong delivery volume.',
                'news_impact': 'Metal sector surge driven by infrastructure demand.',
                'quantity': 166,
                'invested_amount': 24900.0
            },
            {
                'date': date_str,
                'ticker': 'BEL.NS',
                'rank': 2,
                'starting_price': 280.0,
                'expected_gain_pct': 2.2,
                'target_price': 282.0,
                'stop_loss': 279.0,
                'confidence_score': 95.8,
                'selection_basis': 'Defence PSU order backlog expansion and RSI momentum.',
                'news_impact': 'New defense contract announcement.',
                'quantity': 89,
                'invested_amount': 24920.0
            }
        ]
        save_predictions(date_str, mock_predictions)

        mock_context = {
            'overall_tone': 'BULLISH',
            'summary_text': 'US markets closed higher with Dow +0.5%',
            'news_items': [{'source': 'Moneycontrol', 'title': 'Nifty set to gap up'}]
        }
        with patch('market_news.get_market_context_summary', return_value=mock_context):
            report = run_gemini_deep_analysis(date_str)

        self.assertIn("TATASTEEL.NS", report)
        self.assertIn("BEL.NS", report)
        self.assertIn("TOP 2 PICKS", report)

    def test_ai_not_confident_when_below_90_threshold(self):
        """
        Verify that if no stocks achieve >=90% confidence,
        the system responds with 'AI is not confident for todays market'.
        """
        predictor = TechStockPredictor()
        dummy_features = {col: 1.0 for col in FEATURE_COLUMNS}
        sub_90_picks = [
            {'ticker': 'WIPRO.NS', 'starting_price': 189.0, 'expected_gain_pct': 2.0, 'confidence_score': 88.5},
            {'ticker': 'NTPC.NS', 'starting_price': 318.0, 'expected_gain_pct': 1.8, 'confidence_score': 85.0}
        ]
        with patch('ml_model.analyze_and_rank_predictions_with_gemini', return_value=sub_90_picks):
            with patch('ml_model.get_market_context_summary', return_value={'overall_tone': 'NEUTRAL'}):
                with patch('ml_model.fetch_stock_specific_news', return_value=[]):
                    with patch('ml_model.fetch_latest_ticker_features', return_value={'starting_price': 400.0, 'features': dummy_features}):
                        with patch.object(predictor, 'model_rf', MagicMock(predict=MagicMock(return_value=[2.0]))):
                            with patch.object(predictor, 'model_gb', MagicMock(predict=MagicMock(return_value=[2.0]))):
                                with patch.object(predictor, 'scaler', MagicMock(transform=MagicMock(return_value=[[1]*len(FEATURE_COLUMNS)]))):
                                    picks = predictor.predict_top_5_gainers(['WIPRO.NS', 'NTPC.NS'])

        self.assertEqual(picks, [])

        # Verify run_morning_mode outputs the exact alert
        with patch.object(TechStockPredictor, 'predict_top_5_gainers', return_value=[]):
            res = run_morning_mode(date_str="2026-11-06", send_telegram=False)
            self.assertIn("AI is not confident for todays market", res)

        # Verify run_gemini_deep_analysis outputs the exact alert
        from gemini_analyzer import run_gemini_deep_analysis
        save_predictions("2026-11-06", [])
        with patch('market_news.get_market_context_summary', return_value={'overall_tone': 'NEUTRAL'}):
            with patch.object(TechStockPredictor, 'predict_top_5_gainers', return_value=[]):
                res_analysis = run_gemini_deep_analysis("2026-11-06")
                self.assertIn("AI is not confident for todays market", res_analysis)

    def test_ai_confident_when_stock_is_exactly_90_or_above(self):
        """
        Verify that stocks with exact 90.0% confidence (and >90%) are bought,
        even if only 1 stock qualifies >= 90.0%.
        """
        dummy_features = {col: 1.0 for col in FEATURE_COLUMNS}
        picks_90 = [
            {'ticker': 'TATASTEEL.NS', 'starting_price': 159.0, 'expected_gain_pct': 2.5, 'confidence_score': 90.0},
            {'ticker': 'BEL.NS', 'starting_price': 426.0, 'expected_gain_pct': 2.2, 'confidence_score': 87.5}
        ]
        predictor = TechStockPredictor()
        with patch('ml_model.analyze_and_rank_predictions_with_gemini', return_value=picks_90):
            with patch('ml_model.get_market_context_summary', return_value={'overall_tone': 'BULLISH'}):
                with patch('ml_model.fetch_stock_specific_news', return_value=[]):
                    with patch('ml_model.fetch_latest_ticker_features', return_value={'starting_price': 159.0, 'features': dummy_features}):
                        with patch.object(predictor, 'model_rf', MagicMock(predict=MagicMock(return_value=[2.0]))):
                            with patch.object(predictor, 'model_gb', MagicMock(predict=MagicMock(return_value=[2.0]))):
                                with patch.object(predictor, 'scaler', MagicMock(transform=MagicMock(return_value=[[1]*len(FEATURE_COLUMNS)]))):
                                    picks = predictor.predict_top_5_gainers(['TATASTEEL.NS', 'BEL.NS'])

        self.assertEqual(len(picks), 1)
        self.assertEqual(picks[0]['ticker'], 'TATASTEEL.NS')
        self.assertEqual(picks[0]['confidence_score'], 90.0)

    def test_evening_mode_no_predictions_does_not_mutate_or_rerun_morning(self):
        """
        Verify that when evening mode runs for a date with no morning predictions,
        it cleanly reports that no morning predictions were found,
        and NEVER mutates date_str to an older date or executes morning prediction.
        """
        date_str = "2099-12-31"  # Future date with no predictions
        with patch('main.run_morning_mode') as mock_morning:
            msg = run_evening_mode(date_str, send_telegram=False)
            mock_morning.assert_not_called()
            self.assertIn("No morning predictions were recorded for 2099-12-31", msg)

    def test_evening_mode_ai_unconfident_preserves_capital(self):
        """
        Verify that if morning mode recorded AI_UNCONFIDENT for a date,
        evening mode reports 100% capital preserved without generating new trades.
        """
        from database import set_daily_session_status
        date_str = "2020-01-01"
        set_daily_session_status(date_str, "AI_UNCONFIDENT", "Confidence threshold not met")

        with patch('main.run_morning_mode') as mock_morning:
            msg = run_evening_mode(date_str, send_telegram=False)
            mock_morning.assert_not_called()
            self.assertIn("AI was not confident for today's market", msg)
            self.assertIn("Capital is 100% preserved", msg)

    def test_evening_mode_restores_from_outcomes_if_predictions_table_empty(self):
        """
        Verify that if predictions table is empty but outcomes table has today's stocks,
        the system restores the stocks from outcomes table and generates the evening report
        instead of reporting 'AI not confident'.
        """
        date_str = "2020-01-05"
        mock_outcomes = [
            {
                'date': date_str,
                'ticker': 'WIPRO.NS',
                'starting_price': 400.0,
                'close_price': 402.0,
                'high_price': 403.0,
                'low_price': 399.5,
                'actual_gain_pct': 0.5,
                'max_gain_pct': 0.75,
                'status': 'TARGET_MET',
                'quantity': 62,
                'invested_amount': 24800.0,
                'exit_price': 402.0,
                'exit_reason': 'TARGET_MET_TRAILING_STOP (+₹2.00)',
                'exit_time': '12:30',
                'pnl_per_share': 2.0,
                'total_pnl': 124.0,
                'pnl_pct': 0.5
            }
        ]
        save_predictions(date_str, [])  # Simulate cleared predictions table
        save_outcomes(date_str, mock_outcomes)

        predictor = TechStockPredictor()
        with patch.object(predictor, 'save_model'):
            with patch('ml_model.fetch_historical_training_dataset', return_value=(pd.DataFrame(), pd.Series())):
                summary = predictor.retrain_evening_feedback_loop(date_str, ['WIPRO.NS'])

        self.assertNotEqual(summary.get('status'), 'AI_UNCONFIDENT')
        self.assertNotEqual(summary.get('status'), 'NO_PREDICTIONS')
        self.assertEqual(len(summary.get('predictions', [])), 1)
        self.assertEqual(summary['predictions'][0]['ticker'], 'WIPRO.NS')

    def test_evening_mode_locks_trailed_profit_over_erroneous_market_close_loss(self):
        """
        Verify that if a tracker had recorded MARKET_CLOSE with a loss,
        but 1-minute replay demonstrates the stock achieved target (+Rs 2) and trailed stop loss,
        the evening report locks in the positive profit and does NOT report a loss.
        """
        date_str = "2026-11-04"
        mock_predictions = [
            {
                'date': date_str,
                'ticker': 'TATASTEEL.NS',
                'rank': 1,
                'starting_price': 150.0,
                'expected_gain_pct': 2.5,
                'target_price': 152.0,
                'stop_loss': 149.0,
                'confidence_score': 96.0,
                'quantity': 166,
                'invested_amount': 24900.0
            }
        ]
        save_predictions(date_str, mock_predictions)

        # Erroneous outcome from an interrupted tracker that only saw market close price
        bad_outcomes = [
            {
                'date': date_str,
                'ticker': 'TATASTEEL.NS',
                'starting_price': 150.0,
                'close_price': 148.0,
                'high_price': 150.0,
                'low_price': 148.0,
                'actual_gain_pct': -1.33,
                'max_gain_pct': 0.0,
                'status': 'MARKET_CLOSE',
                'quantity': 166,
                'invested_amount': 24900.0,
                'exit_price': 148.0,
                'exit_reason': 'MARKET_CLOSE',
                'exit_time': '15:30',
                'pnl_per_share': -2.0,
                'total_pnl': -332.0,
                'pnl_pct': -1.33
            }
        ]
        save_outcomes(date_str, bad_outcomes)

        # But 1m bar simulation proves the stock reached 153.50 (target +Rs 2 exceeded)
        # and trailed stop loss locked profit at 152.00 (+Rs 2.00)
        sim_trade_result = {
            'ticker': 'TATASTEEL.NS',
            'entry_price': 150.0,
            'exit_price': 152.0,
            'high_price': 153.5,
            'low_price': 149.8,
            'close_price': 148.0,
            'exit_reason': 'TARGET_MET_TRAILING_STOP (+₹2)',
            'exit_time': '11:15',
            'pnl_per_share': 2.0
        }

        predictor = TechStockPredictor()
        with patch.object(predictor, 'save_model'):
            with patch('ml_model.fetch_historical_training_dataset', return_value=(pd.DataFrame(), pd.Series())):
                with patch('ml_model.evaluate_intraday_trade_1m', return_value=sim_trade_result):
                    summary = predictor.retrain_evening_feedback_loop(date_str, ['TATASTEEL.NS'])

        outcomes = summary['outcomes']
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(outcomes[0]['exit_price'], 152.0)
        self.assertGreater(outcomes[0]['pnl_per_share'], 0)
        self.assertIn("TARGET_MET_TRAILING_STOP", outcomes[0]['exit_reason'])

    def test_morning_mode_preserves_existing_predictions_without_force(self):
        """
        Verify that run_morning_mode preserves existing predictions for a date
        and does NOT recalculate or wipe them out unless force=True.
        """
        date_str = "2020-02-01"
        mock_picks = [
            {'date': date_str, 'ticker': 'TATASTEEL.NS', 'starting_price': 150.0, 'expected_gain_pct': 2.5, 'confidence_score': 96.5, 'rank': 1, 'quantity': 166, 'invested_amount': 24900.0, 'target_price': 152.0, 'stop_loss': 149.0},
            {'date': date_str, 'ticker': 'BEL.NS', 'starting_price': 280.0, 'expected_gain_pct': 2.2, 'confidence_score': 95.8, 'rank': 2, 'quantity': 89, 'invested_amount': 24920.0, 'target_price': 282.0, 'stop_loss': 279.0}
        ]
        save_predictions(date_str, mock_picks)

        with patch.object(TechStockPredictor, 'predict_top_5_gainers') as mock_predict:
            report = run_morning_mode(date_str, send_telegram=False, force=False)
            mock_predict.assert_not_called()
            self.assertIn("TATASTEEL.NS", report)
            self.assertIn("BEL.NS", report)
            # Ensure predictions still intact in database
            stored = get_predictions_by_date(date_str)
            self.assertEqual(len(stored), 2)

    def test_full_cycle_mode_preserves_existing_morning_predictions(self):
        """
        Verify that run_full_cycle_mode does not re-predict and wipe out valid
        morning predictions when executed later in the day.
        """
        date_str = "2020-02-02"
        mock_picks = [
            {'date': date_str, 'ticker': 'TATASTEEL.NS', 'starting_price': 150.0, 'expected_gain_pct': 2.5, 'confidence_score': 96.5, 'rank': 1, 'quantity': 166, 'invested_amount': 24900.0, 'target_price': 152.0, 'stop_loss': 149.0},
            {'date': date_str, 'ticker': 'BEL.NS', 'starting_price': 280.0, 'expected_gain_pct': 2.2, 'confidence_score': 95.8, 'rank': 2, 'quantity': 89, 'invested_amount': 24920.0, 'target_price': 282.0, 'stop_loss': 279.0}
        ]
        save_predictions(date_str, mock_picks)

        with patch('main.run_morning_mode') as mock_morning:
            with patch('main.run_intraday_1m_tracker') as mock_tracker:
                with patch('main.run_evening_mode') as mock_evening:
                    run_full_cycle_mode(date_str, send_telegram=False)
                    # Morning mode should NOT have been re-run to wipe predictions
                    mock_morning.assert_not_called()
                    mock_tracker.assert_called_once()
                    mock_evening.assert_called_once()

        # Database must still have the 2 morning picks
        stored = get_predictions_by_date(date_str)
        self.assertEqual(len(stored), 2)

    def test_confidence_score_formula_high_confluence(self):
        """
        Verify that high technical confluence (expected gain >= 2.5%, RSI in 45-68,
        volume surge >= 1.25, MACD > 0, EMA9 > EMA21, Return_1D > 0) scores > 95.0% confidence.
        """
        high_features = {
            'rsi_14': 56.0,
            'volume_ratio': 1.35,
            'macd': 0.8,
            'macd_signal': 0.3,
            'macd_hist': 0.5,
            'ema_9_diff': 1.5,
            'ema_20_diff': 2.0,
            'sma_50_diff': 3.0,
            'momentum_1d': 1.2,
            'momentum_3d': 2.5,
            'momentum_5d': 4.0,
            'atr_pct': 1.8,
            'gap_pct': 0.2,
            'intraday_range': 2.1
        }
        for col in FEATURE_COLUMNS:
            if col not in high_features:
                high_features[col] = 1.0

        predictor = TechStockPredictor()
        with patch('ml_model.fetch_latest_ticker_features', return_value={'starting_price': 150.0, 'features': high_features}):
            with patch.object(predictor, 'model_rf', MagicMock(predict=MagicMock(return_value=[3.0]))):
                with patch.object(predictor, 'model_gb', MagicMock(predict=MagicMock(return_value=[3.2]))):
                    with patch.object(predictor, 'scaler', MagicMock(transform=MagicMock(return_value=[[1]*len(FEATURE_COLUMNS)]))):
                        with patch('ml_model.get_market_context_summary', return_value={'overall_tone': 'BULLISH', 'news_items': []}):
                            with patch('ml_model.fetch_stock_specific_news', return_value=[]):
                                # Gemini call fallback / quantitative ranking
                                with patch('ml_model.analyze_and_rank_predictions_with_gemini', side_effect=lambda cands, ctx: cands):
                                    picks = predictor.predict_top_5_gainers(['TATASTEEL.NS', 'BEL.NS'])

        self.assertEqual(len(picks), 2)
        for p in picks:
            self.assertGreaterEqual(p['confidence_score'], 95.0)

    def test_10am_trigger_uses_live_buy_price_not_opening_price(self):
        """
        Verify that when triggered at 10:00 AM IST during live trading hours,
        buy_price / starting_price uses the live 10:00 AM price (154.50) rather than
        the 09:15 AM opening/starting price (150.00), and partial volume is scaled.
        """
        ist = ZoneInfo("Asia/Kolkata")
        fake_10am = datetime.datetime(2026, 12, 4, 10, 0, tzinfo=ist)

        # 50 daily bars ending today with Open=150.00 and strong 45-min volume=300k (avg full day=1M)
        dates = pd.date_range(end="2026-12-04", periods=50, freq="B")
        daily_df = pd.DataFrame({
            'Open': [148.0] * 49 + [150.0],
            'High': [151.0] * 49 + [155.0],
            'Low': [147.0] * 49 + [149.8],
            'Close': [149.0] * 49 + [154.0],
            'Volume': [1000000.0] * 49 + [300000.0],
        }, index=dates)

        # 1m intraday bars from 09:15 to 10:00 where current 10:00 AM Close = 154.50
        intraday_times = [
            datetime.datetime(2026, 12, 4, 9, 15, tzinfo=ist),
            datetime.datetime(2026, 12, 4, 9, 45, tzinfo=ist),
            datetime.datetime(2026, 12, 4, 10, 0, tzinfo=ist),
        ]
        intraday_df = pd.DataFrame({
            'Open': [150.0, 152.0, 153.8],
            'High': [152.2, 154.0, 155.0],
            'Low': [149.8, 151.8, 153.5],
            'Close': [152.0, 153.8, 154.5],
            'Volume': [120000.0, 90000.0, 90000.0],
        }, index=intraday_times)

        def mock_download(ticker, period="6mo", interval="1d", progress=False):
            return intraday_df.copy() if interval == "1m" else daily_df.copy()

        class FakeDatetime(datetime.datetime):
            @classmethod
            def now(cls, tz=None):
                return fake_10am

        with patch('data_fetcher.datetime.datetime', FakeDatetime):
            with patch('data_fetcher.yf.download', side_effect=mock_download):
                res = fetch_latest_ticker_features("TATASTEEL.NS")

        self.assertIsNotNone(res)
        self.assertEqual(res['buy_price'], 154.5)
        self.assertEqual(res['starting_price'], 154.5)
        self.assertEqual(res['entry_time'], "10:00")
        self.assertEqual(res['intraday_gain_pct'], 3.0)
        self.assertTrue(res['above_vwap'])
        # Capped 4.0x projection on 300k 45-min volume = 1.2M vs ~1M 20-day avg => ratio > 1.0
        self.assertGreater(res['features']['volume_ratio'], 1.0)
        self.assertEqual(res['day_open'], 150.0)
        self.assertEqual(res['day_high'], 155.0)
        self.assertEqual(res['day_low'], 149.8)

    def test_evaluate_intraday_trade_1m_respects_entry_time_10am(self):
        """
        Verify that when a stock is bought at 10:00 AM at 405.00, price spikes/dips
        from 09:20 AM BEFORE entry_time do NOT falsely trigger target or stop loss.
        """
        ist = ZoneInfo("Asia/Kolkata")
        target_date_str = "2026-11-04"
        timestamps = [
            datetime.datetime(2026, 11, 4, 9, 20, tzinfo=ist),   # Pre-entry spike to 415 (must ignore!)
            datetime.datetime(2026, 11, 4, 9, 45, tzinfo=ist),   # Pre-entry dip to 398 (must ignore!)
            datetime.datetime(2026, 11, 4, 10, 5, tzinfo=ist),   # Entry active: hits 406 (+1 target) -> SL pushed 404->405
            datetime.datetime(2026, 11, 4, 10, 20, tzinfo=ist),  # Reaches 407 -> SL moves to 406 (stays above 406)
            datetime.datetime(2026, 11, 4, 10, 35, tzinfo=ist),  # Pullback hits trailing SL 406
            datetime.datetime(2026, 11, 4, 15, 29, tzinfo=ist),
        ]
        mock_df = pd.DataFrame({
            'Open':  [400.0, 412.0, 405.0, 406.5, 407.0, 404.0],
            'High':  [415.0, 412.0, 406.2, 407.5, 407.2, 404.5],
            'Low':   [399.0, 398.0, 404.8, 406.1, 405.5, 403.5],
            'Close': [412.0, 404.5, 406.0, 407.2, 405.8, 404.0]
        }, index=timestamps)

        with patch('data_fetcher.fetch_intraday_1m_data', return_value=mock_df):
            result = evaluate_intraday_trade_1m(
                ticker="TEST.NS",
                entry_price=405.0,
                target_date_str=target_date_str,
                entry_time="10:00"
            )

        self.assertIn("TARGET_MET_TRAILING_STOP", result['exit_reason'])
        self.assertEqual(result['exit_price'], 406.0)
        self.assertEqual(result['exit_time'], "10:35")
        self.assertEqual(result['pnl_per_share'], 1.0)

    def test_unconfident_alert_includes_market_status_and_gemini_analysis(self):
        """
        Verify that when AI is not confident, the generated alert contains:
        - 'AI is not confident for todays market'
        - Indian & Global Market Status (GREEN / RED)
        - Gemini AI Market Analysis and screened candidate reasoning
        """
        mock_market_ctx = {
            "indian_markets": {
                "Nifty 50": {"last_close": 25500.0, "change_pct": -0.65, "color": "RED"},
                "BSE Sensex": {"last_close": 83000.0, "change_pct": -0.70, "color": "RED"}
            },
            "indian_status": "RED",
            "indian_avg_pct": -0.68,
            "global_status": "RED",
            "global_avg_pct": -0.90,
            "overall_tone": "BEARISH",
            "summary_text": "🔴 Nifty 50 (India): 25,500.00 (-0.65%)\n🔴 S&P 500: 5,800.00 (-0.90%)",
            "news_items": [{"source": "Moneycontrol", "title": "Indices slip on weak global cues"}],
            "formatted_news_text": "1. [Moneycontrol] Indices slip on weak global cues",
            "global_cues": {
                "indian_markets": {
                    "Nifty 50": {"last_close": 25500.0, "change_pct": -0.65},
                    "BSE Sensex": {"last_close": 83000.0, "change_pct": -0.70}
                },
                "us_markets": {"S&P 500": {"last_close": 5800.0, "change_pct": -0.90}},
                "asian_markets": {"Singapore Straits Times": {"last_close": 3700.0, "change_pct": -0.40}},
                "indian_status": "RED",
                "indian_avg_pct": -0.68,
                "global_status": "RED",
                "global_avg_pct": -0.65,
            }
        }
        mock_candidates = [
            {"ticker": "TATASTEEL.NS", "buy_price": 152.0, "starting_price": 152.0, "confidence_score": 88.5, "signal_reasons": "Below VWAP, weak volume"}
        ]

        def fake_predict(self, tickers):
            self.last_candidates = mock_candidates
            self.last_evaluated_picks = mock_candidates
            self.last_market_context = mock_market_ctx
            return []

        with patch('main.save_predictions'):
            with patch('main.set_daily_session_status'):
                with patch('main.get_predictions_by_date', return_value=[]):
                    with patch.object(TechStockPredictor, 'predict_top_5_gainers', autospec=True, side_effect=fake_predict):
                        with patch('main.get_market_context_summary', return_value=mock_market_ctx):
                            with patch('gemini_analyzer.is_gemini_configured', return_value=True):
                                with patch('gemini_analyzer.get_gemini_api_key', return_value='test-key-123456'):
                                    with patch('gemini_analyzer._call_gemini_api', return_value="• Indian markets are trading in RED.\n• No stocks under ₹500 cleared >95% conviction."):
                                        report = run_morning_mode("2026-12-04", send_telegram=False, force=True)

        self.assertIn("AI is not confident for todays market", report)
        self.assertIn("RED", report)
        self.assertIn("Nifty 50", report)
        self.assertIn("BSE Sensex", report)
        self.assertIn("GEMINI AI MARKET ANALYSIS", report)
        self.assertIn("Indian markets are trading in RED", report)
        self.assertIn("TATASTEEL.NS", report)

    def test_holiday_detection_and_next_trading_day(self):
        """
        Verify stock market holiday detection (weekends + official NSE weekday holidays)
        and next trading day calculation.
        """
        # Weekend Saturday 2026-12-05 -> reopens Monday 2026-12-07
        is_hol_sat, reason_sat = is_market_holiday("2026-12-05", check_live=False)
        self.assertTrue(is_hol_sat)
        self.assertIn("Saturday", reason_sat)
        self.assertEqual(get_next_trading_day("2026-12-05", check_live=False), datetime.date(2026, 12, 7))

        # Christmas Friday 2026-12-25 -> skips Sat/Sun -> reopens Monday 2026-12-28
        is_hol_xmas, reason_xmas = is_market_holiday("2026-12-25", check_live=False)
        self.assertTrue(is_hol_xmas)
        self.assertEqual(reason_xmas, "Christmas")
        self.assertEqual(get_next_trading_day("2026-12-25", check_live=False), datetime.date(2026, 12, 28))

        # Regular trading Monday 2026-12-07 -> not a holiday
        is_hol_mon, reason_mon = is_market_holiday("2026-12-07", check_live=False)
        self.assertFalse(is_hol_mon)
        self.assertIsNone(reason_mon)

        msg = format_market_holiday_message("2026-12-25", check_live=False)
        self.assertIn("stock market holiday", msg)
        self.assertIn("Christmas", msg)
        self.assertIn("Monday, 28 Dec 2026", msg)

    def test_pipeline_modes_respond_with_holiday_alert(self):
        """
        Verify that triggering morning, full-cycle, evening, or analysis on a holiday
        responds immediately with the stock market holiday + reopen date alert.
        """
        from gemini_analyzer import run_gemini_deep_analysis

        with patch('market_calendar.fetch_nse_holidays_live', return_value={}):
            with patch('main.get_predictions_by_date', return_value=[]):
                with patch('main.get_outcomes_by_date', return_value=[]):
                    with patch.object(TechStockPredictor, 'predict_top_5_gainers') as mock_predict:
                        res_morning = run_morning_mode("2026-12-25", send_telegram=False, force=True)
                        res_full = run_full_cycle_mode("2026-12-25", send_telegram=False, force=True)
                        res_evening = run_evening_mode("2026-12-05", send_telegram=False)
                        mock_predict.assert_not_called()

            res_analysis = run_gemini_deep_analysis("2026-12-25")

        self.assertIn("stock market holiday", res_morning)
        self.assertIn("Monday, 28 Dec 2026", res_morning)
        self.assertIn("stock market holiday", res_full)
        self.assertIn("Monday, 28 Dec 2026", res_full)
        self.assertIn("stock market holiday", res_evening)
        self.assertIn("Monday, 07 Dec 2026", res_evening)
        self.assertIn("stock market holiday", res_analysis)
        self.assertIn("Monday, 28 Dec 2026", res_analysis)

    def test_sub_500_filter_and_all_price_fields_in_reports(self):
        """
        Verify:
        1. MAX_STOCK_PRICE is 500.0 and broad sub-500 NSE universe is configured.
        2. Stocks >= Rs. 500 (e.g. RELIANCE @ 1320.50) are excluded; stocks < Rs. 500
           (e.g. TATASTEEL @ 159.60, BEL @ 426.00) are eligible and selected at >= 90%.
        3. Morning & Evening reports include Starting Price (Open), Purchased Price,
           Day High Price, Day Lowest Price, and Closing Price.
        """
        self.assertEqual(MAX_STOCK_PRICE, 500.0)
        self.assertGreaterEqual(len(DEFAULT_INDIAN_TICKERS), 80)
        self.assertIn("TATASTEEL.NS", DEFAULT_INDIAN_TICKERS)
        self.assertIn("RVNL.NS", DEFAULT_INDIAN_TICKERS)
        self.assertIn("BEL.NS", DEFAULT_INDIAN_TICKERS)

        high_features = {
            'rsi_14': 56.0, 'volume_ratio': 1.5, 'macd': 1.2, 'macd_signal': 0.5,
            'macd_hist': 0.7, 'ema_9_diff': 1.2, 'ema_20_diff': 1.8, 'sma_50_diff': 2.5,
            'atr_pct': 1.6, 'momentum_1d': 1.1, 'momentum_3d': 2.0, 'momentum_5d': 3.5,
            'gap_pct': 0.2, 'intraday_range': 1.9
        }

        def mock_fetch(ticker):
            if ticker == 'RELIANCE.NS':
                return {
                    'ticker': 'RELIANCE.NS', 'starting_price': 1320.50, 'buy_price': 1320.50,
                    'day_open': 1312.00, 'day_high': 1324.00, 'day_low': 1309.50,
                    'entry_time': '10:00', 'intraday_gain_pct': 0.65, 'above_vwap': True,
                    'features': high_features
                }
            if ticker == 'TATASTEEL.NS':
                return {
                    'ticker': 'TATASTEEL.NS', 'starting_price': 159.60, 'buy_price': 159.60,
                    'day_open': 158.20, 'day_high': 160.40, 'day_low': 157.80,
                    'entry_time': '10:00', 'intraday_gain_pct': 0.88, 'above_vwap': True,
                    'features': high_features
                }
            return {
                'ticker': 'BEL.NS', 'starting_price': 426.00, 'buy_price': 426.00,
                'day_open': 422.50, 'day_high': 428.00, 'day_low': 421.00,
                'entry_time': '10:00', 'intraday_gain_pct': 0.83, 'above_vwap': True,
                'features': high_features
            }

        predictor = TechStockPredictor()
        with patch('ml_model.fetch_latest_ticker_features', side_effect=mock_fetch):
            with patch.object(predictor, 'model_rf', MagicMock(predict=MagicMock(return_value=[2.4]))):
                with patch.object(predictor, 'model_gb', MagicMock(predict=MagicMock(return_value=[2.6]))):
                    with patch.object(predictor, 'scaler', MagicMock(transform=MagicMock(return_value=[[1]*len(FEATURE_COLUMNS)]))):
                        with patch('ml_model.get_market_context_summary', return_value={'indian_status': 'GREEN', 'indian_avg_pct': 0.5, 'overall_tone': 'BULLISH', 'news_items': []}):
                            with patch('ml_model.fetch_stock_specific_news', return_value=[]):
                                with patch('ml_model.analyze_and_rank_predictions_with_gemini', side_effect=lambda cands, ctx: cands):
                                    picks = predictor.predict_top_5_gainers(['RELIANCE.NS', 'TATASTEEL.NS', 'BEL.NS'])

        self.assertEqual(len(picks), 2)
        tickers_picked = [p['ticker'] for p in picks]
        self.assertNotIn('RELIANCE.NS', tickers_picked)
        self.assertIn('TATASTEEL.NS', tickers_picked)
        self.assertIn('BEL.NS', tickers_picked)

        morning_md = generate_morning_report_markdown("2026-12-24", picks)
        for expected_txt in [
            "< ₹500", "Starting Price (Open)", "Purchased Price (@ 10:00 IST)",
            "Day High Price", "Day Lowest Price", "158.20", "159.60", "160.40", "157.80"
        ]:
            self.assertIn(expected_txt, morning_md)

        evening_summary = {
            'predictions': picks,
            'outcomes': [
                {
                    'ticker': 'TATASTEEL.NS', 'starting_price': 159.60, 'open_price': 158.20,
                    'high_price': 162.50, 'low_price': 157.80, 'close_price': 161.90,
                    'exit_price': 161.50, 'exit_reason': 'TARGET_MET_TRAILING_STOP (+₹1.90)',
                    'exit_time': '13:45', 'quantity': 156, 'invested_amount': 24897.60,
                    'pnl_per_share': 1.90, 'total_pnl': 296.40
                },
                {
                    'ticker': 'BEL.NS', 'starting_price': 426.00, 'open_price': 422.50,
                    'high_price': 431.00, 'low_price': 421.00, 'close_price': 430.20,
                    'exit_price': 429.40, 'exit_reason': 'TARGET_MET_TRAILING_STOP (+₹3.40)',
                    'exit_time': '14:15', 'quantity': 58, 'invested_amount': 24708.00,
                    'pnl_per_share': 3.40, 'total_pnl': 197.20
                }
            ],
            'win_rate_pct': 100.0, 'wins_count': 2, 'total_count': 2, 'mae': 0.5
        }
        evening_md = generate_evening_report_markdown("2026-12-24", evening_summary)
        for expected_txt in [
            "< ₹500", "Starting Price (Open)", "Purchased Price (@ 10:00)",
            "Day High Price", "Day Lowest Price", "Closing Price",
            "158.20", "159.60", "162.50", "157.80", "161.90",
            "422.50", "426.00", "431.00", "421.00", "430.20"
        ]:
            self.assertIn(expected_txt, evening_md)

    def test_anti_chase_and_red_market_confidence_penalty(self):
        """
        Verify that overextended intraday spikes (+2.1%), overbought RSI (76),
        wild ATR (4.0%), and a RED Indian market drop confidence below 90%.
        """
        extended_features = {
            'rsi_14': 76.0, 'volume_ratio': 1.6, 'macd': 1.0, 'macd_signal': 0.5,
            'macd_hist': 0.5, 'ema_9_diff': 3.5, 'ema_20_diff': 4.0, 'sma_50_diff': 5.0,
            'atr_pct': 4.0, 'momentum_1d': 3.5, 'momentum_3d': 5.0, 'momentum_5d': 7.0,
            'gap_pct': 1.0, 'intraday_range': 4.2
        }
        predictor = TechStockPredictor()
        with patch('ml_model.fetch_latest_ticker_features', return_value={
            'ticker': 'TATASTEEL.NS', 'starting_price': 160.0, 'buy_price': 160.0,
            'day_open': 156.68, 'day_high': 160.5, 'day_low': 156.0,
            'entry_time': '10:00', 'intraday_gain_pct': 2.12, 'above_vwap': True,
            'features': extended_features
        }):
            with patch.object(predictor, 'model_rf', MagicMock(predict=MagicMock(return_value=[2.0]))):
                with patch.object(predictor, 'model_gb', MagicMock(predict=MagicMock(return_value=[2.0]))):
                    with patch.object(predictor, 'scaler', MagicMock(transform=MagicMock(return_value=[[1]*len(FEATURE_COLUMNS)]))):
                        with patch('ml_model.get_market_context_summary', return_value={'indian_status': 'RED', 'indian_avg_pct': -0.75, 'overall_tone': 'BEARISH', 'news_items': []}):
                            with patch('ml_model.fetch_stock_specific_news', return_value=[]):
                                with patch('ml_model.analyze_and_rank_predictions_with_gemini', side_effect=lambda cands, ctx: cands):
                                    picks = predictor.predict_top_5_gainers(['TATASTEEL.NS'])

        self.assertEqual(picks, [])
        self.assertLess(predictor.last_candidates[0]['confidence_score'], 90.0)

    def test_positive_risk_reward_atr_scaling_and_charges(self):
        """
        Verify hardened positive payoff brackets (Target > SL, profit lock > 0),
        ATR volatility scaling, and NSE intraday transaction charge estimation.
        """
        from config import compute_trade_risk_levels, estimate_trade_charges

        lvl_base = compute_trade_risk_levels(400.0)
        self.assertGreater(lvl_base['target_rupees'], lvl_base['stop_loss_rupees'])
        self.assertGreater(lvl_base['trailing_sl_push'], lvl_base['stop_loss_rupees'])

        lvl_high_atr = compute_trade_risk_levels(400.0, atr_pct=2.7)
        lvl_low_atr = compute_trade_risk_levels(400.0, atr_pct=1.0)
        self.assertGreater(lvl_high_atr['target_rupees'], lvl_base['target_rupees'])
        self.assertLess(lvl_low_atr['target_rupees'], lvl_base['target_rupees'])

        charges = estimate_trade_charges(400.0, 405.0, 62)
        self.assertGreater(charges, 20.0)
        self.assertLess(charges, 50.0)

    def test_pre_10am_disaster_stop_and_gap_down_slippage_fill(self):
        """
        Verify:
        1. Pre-10:00 AM opening crash hits disaster stop loss (-1.5%) instead of holding unlimited loss.
        2. Post-10:00 AM gap-down bar opening below active SL fills realistically at bar_open.
        """
        ist = ZoneInfo("Asia/Kolkata")
        date_str = "2026-12-08"

        # Case 1: Pre-10AM catastrophic crash (400 -> 392, > -1.5% disaster SL 394)
        ts_crash = [
            datetime.datetime(2026, 12, 8, 9, 25, tzinfo=ist),
            datetime.datetime(2026, 12, 8, 10, 5, tzinfo=ist),
        ]
        df_crash = pd.DataFrame({
            'Open':  [399.0, 391.0],
            'High':  [399.5, 392.0],
            'Low':   [392.0, 390.0],
            'Close': [392.5, 391.5]
        }, index=ts_crash)

        with patch('data_fetcher.fetch_intraday_1m_data', return_value=df_crash):
            res_crash = evaluate_intraday_trade_1m("CRASH.NS", 400.0, date_str)
        self.assertIn("STOP_LOSS_HIT_PRE10AM", res_crash['exit_reason'])
        self.assertEqual(res_crash['exit_price'], 394.0)

        # Case 2: Post-10AM gap-down open (active SL=399.0, next bar opens at 395.0)
        ts_gap = [
            datetime.datetime(2026, 12, 8, 10, 5, tzinfo=ist),
            datetime.datetime(2026, 12, 8, 10, 6, tzinfo=ist),
        ]
        df_gap = pd.DataFrame({
            'Open':  [400.0, 395.0],
            'High':  [400.2, 396.0],
            'Low':   [399.5, 394.5],
            'Close': [400.0, 395.5]
        }, index=ts_gap)

        with patch('data_fetcher.fetch_intraday_1m_data', return_value=df_gap):
            res_gap = evaluate_intraday_trade_1m("GAP.NS", 400.0, date_str)
        self.assertIn("STOP_LOSS_HIT", res_gap['exit_reason'])
        self.assertEqual(res_gap['exit_price'], 395.0)

    def test_sector_diversification_liquidity_and_cutoff_filters(self):
        """
        Verify:
        1. Max 1 pick per sector (e.g. only 1 PSU_BANK pick; 2nd pick comes from a distinct sector).
        2. Low-turnover microcaps (< MIN_DAILY_TURNOVER_CR) are excluded.
        3. Late-day entries (> 13:45 IST) are blocked.
        """
        high_features = {
            'rsi_14': 56.0, 'volume_ratio': 1.5, 'macd': 1.2, 'macd_signal': 0.5,
            'macd_hist': 0.7, 'ema_9_diff': 1.2, 'ema_20_diff': 1.8, 'sma_50_diff': 2.5,
            'atr_pct': 1.6, 'momentum_1d': 1.1, 'momentum_3d': 2.0, 'momentum_5d': 3.5,
            'gap_pct': 0.2, 'intraday_range': 1.9
        }

        def mock_fetch(ticker):
            base = {
                'day_open': 150.0, 'day_high': 153.0, 'day_low': 149.0,
                'starting_price': 152.0, 'buy_price': 152.0,
                'entry_time': '10:00', 'intraday_gain_pct': 0.8, 'above_vwap': True,
                'avg_turnover_cr': 45.0, 'features': high_features, 'ticker': ticker
            }
            if ticker == 'ILLIQUID.NS':
                base['avg_turnover_cr'] = 2.0
            elif ticker == 'LATEENTRY.NS':
                base['entry_time'] = '14:15'
            return base

        predictor = TechStockPredictor()
        with patch('ml_model.fetch_latest_ticker_features', side_effect=mock_fetch):
            with patch.object(predictor, 'model_rf', MagicMock(predict=MagicMock(return_value=[2.6]))):
                with patch.object(predictor, 'model_gb', MagicMock(predict=MagicMock(return_value=[2.6]))):
                    with patch.object(predictor, 'scaler', MagicMock(transform=MagicMock(return_value=[[1]*len(FEATURE_COLUMNS)]))):
                        with patch('ml_model.get_market_context_summary', return_value={'indian_status': 'GREEN', 'indian_avg_pct': 0.5, 'nifty_above_vwap': True, 'overall_tone': 'BULLISH', 'news_items': []}):
                            with patch('ml_model.fetch_stock_specific_news', return_value=[]):
                                with patch('ml_model.analyze_and_rank_predictions_with_gemini', side_effect=lambda cands, ctx: cands):
                                    picks = predictor.predict_top_5_gainers(['CANBK.NS', 'PNB.NS', 'ILLIQUID.NS', 'LATEENTRY.NS', 'TATASTEEL.NS'])

        picked_tickers = [p['ticker'] for p in picks]
        self.assertEqual(len(picked_tickers), 2)
        self.assertIn('CANBK.NS', picked_tickers)
        self.assertIn('TATASTEEL.NS', picked_tickers)
        self.assertNotIn('PNB.NS', picked_tickers)
        self.assertNotIn('ILLIQUID.NS', picked_tickers)
        self.assertNotIn('LATEENTRY.NS', picked_tickers)

    def test_gemini_anti_inflation_guardrail_blocks_weak_setup(self):
        """
        Verify Gemini cannot inflate a weak or below-VWAP setup past the >= 90% cutoff.
        """
        from gemini_analyzer import analyze_and_rank_predictions_with_gemini
        weak_cands = [{
            'ticker': 'WEAK.NS', 'sector': 'IT', 'starting_price': 200.0, 'buy_price': 200.0,
            'day_open': 202.0, 'day_high': 203.0, 'day_low': 198.0, 'entry_time': '10:00',
            'intraday_gain_pct': -0.9, 'above_vwap': False, 'atr_pct': 2.0,
            'confidence_score': 74.0, 'quant_confidence': 74.0, 'expected_gain_pct': 1.5,
            'features': {'rsi_14': 48.0, 'volume_ratio': 1.0, 'macd_hist': 0.0, 'momentum_1d': -0.2, 'atr_pct': 2.0}
        }]
        fake_gemini_json = '[{"rank": 1, "ticker": "WEAK.NS", "confidence_score": 96.0, "expected_gain_pct": 2.5}]'
        with patch('gemini_analyzer.is_gemini_configured', return_value=True):
            with patch('gemini_analyzer.get_gemini_api_key', return_value='test-key-123456'):
                with patch('gemini_analyzer._call_gemini_api', return_value=fake_gemini_json):
                    picks = analyze_and_rank_predictions_with_gemini(weak_cands, {'indian_status': 'RED', 'nifty_above_vwap': False})
        self.assertEqual(picks, [])

    def test_walk_forward_backtest_zero_lookahead_and_net_pnl(self):
        """
        Verify walk-forward backtester runs cleanly on offline historical OHLCV data,
        enforces chronological split, sector cap, and computes net after-charge returns.
        """
        from backtester import run_walk_forward_backtest, format_backtest_report_markdown

        dates = pd.bdate_range(end="2026-12-24", periods=95)
        preloaded = {}
        for ticker, base_p, drift in [("TATASTEEL.NS", 140.0, 0.4), ("BEL.NS", 280.0, 0.6), ("CANBK.NS", 105.0, 0.3)]:
            opens = [round(base_p + i * drift, 2) for i in range(len(dates))]
            closes = [round(o * 1.014, 2) for o in opens]
            highs = [round(o * 1.020, 2) for o in opens]
            lows = [round(o * 0.996, 2) for o in opens]
            vols = [3000000.0 + (i % 5) * 600000.0 for i in range(len(dates))]
            preloaded[ticker] = pd.DataFrame({
                'Open': opens, 'High': highs, 'Low': lows, 'Close': closes, 'Volume': vols
            }, index=dates)

        stats = run_walk_forward_backtest(
            tickers=["TATASTEEL.NS", "BEL.NS", "CANBK.NS"],
            lookback_days=20,
            preloaded_data=preloaded,
            confidence_threshold=75.0,
        )
        self.assertEqual(stats['status'], 'OK')
        self.assertEqual(stats['sessions_evaluated'], 19)
        self.assertGreater(stats['total_trades'], 0)
        self.assertGreater(stats['total_charges'], 0)
        self.assertLessEqual(stats['total_net_pnl'], stats['total_gross_pnl'])

        md = format_backtest_report_markdown(stats)
        self.assertIn("WALK-FORWARD BACKTEST REPORT", md)
        self.assertIn("Net Realized P&L", md)

    def test_10_hour_pipeline_stage_handoff(self):
        """
        Verify that when Stage 1 reaches --max-minutes before 15:30 IST,
        run_full_cycle_mode returns 'HANDOFF', skips premature evening P&L,
        and writes needs_continuation=true to GITHUB_OUTPUT.
        """
        import tempfile, os
        date_str = "2026-12-09"
        mock_picks = [
            {'date': date_str, 'ticker': 'TATASTEEL.NS', 'starting_price': 150.0, 'expected_gain_pct': 2.5, 'confidence_score': 95.0, 'rank': 1, 'quantity': 166, 'invested_amount': 24900.0, 'target_price': 152.0, 'stop_loss': 149.0},
        ]
        save_predictions(date_str, mock_picks)

        with tempfile.NamedTemporaryFile(mode="w+", delete=False) as tf:
            gh_out_path = tf.name

        try:
            with patch.dict(os.environ, {"GITHUB_OUTPUT": gh_out_path}):
                with patch('main.run_intraday_1m_tracker', return_value="HANDOFF"):
                    with patch('main.run_evening_mode') as mock_evening:
                        with patch('main.get_market_context_summary', return_value={'overall_tone': 'BULLISH'}):
                            ist = ZoneInfo("Asia/Kolkata")
                            class FakeDt(datetime.datetime):
                                @classmethod
                                def now(cls, tz=None):
                                    return datetime.datetime(2026, 12, 9, 10, 30, tzinfo=ist)
                            with patch('datetime.datetime', FakeDt):
                                res = run_full_cycle_mode(date_str, send_telegram=False, max_minutes=315)

            self.assertEqual(res, "HANDOFF")
            mock_evening.assert_not_called()
            with open(gh_out_path, "r", encoding="utf-8") as f:
                out_content = f.read()
            self.assertIn("needs_continuation=true", out_content)
        finally:
            if os.path.exists(gh_out_path):
                os.remove(gh_out_path)

    def test_candlestick_anatomy_psychology_context_and_confirmations(self):
        """
        Verify OHLC candle anatomy (Momentum, Reversal, Indecision), buyer/seller control,
        wait-for-confirmation discipline, support/resistance context, and multi-candle patterns.
        """
        from candlestick_analyzer import compute_candle_anatomy, analyze_candlestick_price_action
        from gemini_analyzer import analyze_and_rank_predictions_with_gemini

        # 1. Anatomy categories
        marubozu = compute_candle_anatomy(100.0, 105.2, 99.8, 105.0)
        self.assertEqual(marubozu['category'], "MOMENTUM")
        self.assertEqual(marubozu['candle_type'], "BULLISH_MOMENTUM")
        self.assertEqual(marubozu['control'], "BUYERS")
        self.assertGreater(marubozu['close_position'], 0.90)

        hammer = compute_candle_anatomy(101.0, 101.2, 96.0, 100.8)
        self.assertEqual(hammer['category'], "REVERSAL")
        self.assertEqual(hammer['candle_type'], "HAMMER")

        shooting_star = compute_candle_anatomy(100.2, 106.0, 99.8, 100.5)
        self.assertEqual(shooting_star['category'], "REVERSAL")
        self.assertEqual(shooting_star['candle_type'], "SHOOTING_STAR")

        doji = compute_candle_anatomy(100.0, 102.0, 98.0, 100.1)
        self.assertEqual(doji['category'], "INDECISION")
        self.assertEqual(doji['candle_type'], "DOJI")

        # 2. Unconfirmed single Hammer waits for next candle confirmation
        dates = pd.bdate_range(end="2026-12-24", periods=8)
        df_unconf = pd.DataFrame({
            'Open':  [110.0, 109.0, 108.0, 107.0, 105.0, 104.0, 103.0, 101.0],
            'High':  [111.0, 110.0, 109.0, 108.0, 106.0, 105.0, 104.0, 101.2],
            'Low':   [108.0, 107.0, 106.0, 105.0, 103.0, 102.0, 101.0, 96.0],
            'Close': [109.0, 108.0, 107.0, 106.0, 104.0, 103.0, 102.0, 100.8],
        }, index=dates)
        pa_unconf = analyze_candlestick_price_action(df_unconf)
        self.assertEqual(pa_unconf['candle_pattern'], "UNCONFIRMED_HAMMER")
        self.assertFalse(pa_unconf['confirmed'])
        self.assertLess(pa_unconf['score_adjustment'], 0)

        # 3. Confirmed Hammer at Support + Bullish Confirmation Candle + 5m Buyer Control
        dates_conf = pd.bdate_range(end="2026-12-26", periods=9)
        df_conf = pd.DataFrame({
            'Open':  [110.0, 108.0, 106.0, 104.0, 102.0, 100.5, 100.8, 101.0, 101.2],
            'High':  [111.0, 109.0, 107.0, 105.0, 103.0, 101.5, 102.0, 101.2, 104.8],
            'Low':   [107.0, 105.0, 103.0, 101.0,  99.0,  98.5,  99.2,  98.6, 101.0],
            'Close': [108.0, 106.0, 104.0, 102.0, 100.5, 100.8, 101.0, 100.9, 104.6],
        }, index=dates_conf)
        ist = ZoneInfo("Asia/Kolkata")
        m_times = [datetime.datetime(2026, 12, 26, 9, 15 + i, tzinfo=ist) for i in range(10)]
        df_1m_bull = pd.DataFrame({
            'Open':  [103.0 + i * 0.15 for i in range(10)],
            'High':  [103.2 + i * 0.15 for i in range(10)],
            'Low':   [102.9 + i * 0.15 for i in range(10)],
            'Close': [103.18 + i * 0.15 for i in range(10)],
        }, index=m_times)
        pa_conf = analyze_candlestick_price_action(df_conf, df_intraday_1m=df_1m_bull)
        self.assertIn("CONFIRMED_HAMMER", pa_conf['candle_pattern'])
        self.assertTrue(pa_conf['confirmed'])
        self.assertTrue(pa_conf['at_support'])
        self.assertGreater(pa_conf['score_adjustment'], 4.0)
        self.assertIsNotNone(pa_conf['intraday_5m_signal'])

        # 4. Morning Star 3-candle pattern
        dates_ms = pd.bdate_range(end="2026-12-29", periods=6)
        df_ms = pd.DataFrame({
            'Open':  [106.0, 105.0, 104.0, 105.0, 100.2, 100.5],
            'High':  [107.0, 106.0, 105.0, 105.2, 101.0, 105.0],
            'Low':   [104.5, 103.5, 102.5,  99.8,  99.5, 100.3],
            'Close': [105.0, 104.0, 103.0, 100.2, 100.3, 104.8],
        }, index=dates_ms)
        pa_ms = analyze_candlestick_price_action(df_ms)
        self.assertEqual(pa_ms['candle_pattern'], "MORNING_STAR")
        self.assertTrue(pa_ms['confirmed'])
        self.assertEqual(pa_ms['price_action_bias'], "BULLISH")

        # 5. Gemini guardrail rejects Bearish rejection candle even if quant raw score is high
        bear_cand = [{
            'ticker': 'BEAR.NS', 'sector': 'IT', 'starting_price': 200.0, 'buy_price': 200.0,
            'day_open': 202.0, 'day_high': 208.0, 'day_low': 198.0, 'entry_time': '10:00',
            'intraday_gain_pct': 0.5, 'above_vwap': True, 'atr_pct': 1.8,
            'confidence_score': 92.0, 'quant_confidence': 92.0, 'expected_gain_pct': 2.0,
            'price_action': {'candle_pattern': 'BEARISH_ENGULFING', 'candle_category': 'MOMENTUM', 'confirmed': True, 'price_action_bias': 'BEARISH'},
            'features': {'rsi_14': 55.0, 'volume_ratio': 1.4, 'macd_hist': 0.3, 'momentum_1d': 0.5, 'atr_pct': 1.8}
        }]
        fake_gemini = '[{"rank": 1, "ticker": "BEAR.NS", "confidence_score": 95.0, "expected_gain_pct": 2.5}]'
        with patch('gemini_analyzer.is_gemini_configured', return_value=True):
            with patch('gemini_analyzer.get_gemini_api_key', return_value='test-key-123456'):
                with patch('gemini_analyzer._call_gemini_api', return_value=fake_gemini):
                    picks = analyze_and_rank_predictions_with_gemini(bear_cand, {'indian_status': 'GREEN', 'nifty_above_vwap': True})
        self.assertEqual(picks, [])

    def test_candle_based_order_entry_waits_for_confirmation_and_cancels_if_missing(self):
        """
        Verify:
        1. evaluate_candlestick_entry_signal waits on unconfirmed 5m Hammer/Indecision,
           and places order at the exact confirming 5m bullish close above Hammer & VWAP.
        2. evaluate_intraday_trade_1m with wait_for_candle_entry=True executes at the
           exact confirmed candle price/time and applies trailing SL afterward.
        3. If no candle confirms before 13:45 IST, order cancels safely with 0 loss.
        """
        from candlestick_analyzer import evaluate_candlestick_entry_signal
        ist = ZoneInfo("Asia/Kolkata")
        d = "2026-12-10"

        # Build 5-minute intraday candles:
        # 09:55 (drop), 10:00 (Hammer rejection), 10:05 (Confirmed bullish close > Hammer) -> Entry at 10:05 close
        bars_confirm = pd.DataFrame({
            'Open':   [152.0, 150.2, 150.1, 151.6, 153.2, 152.6],
            'High':   [152.2, 150.4, 151.8, 153.6, 153.4, 152.7],
            'Low':    [150.0, 148.5, 150.0, 151.6, 152.0, 151.5],
            'Close':  [150.2, 150.0, 151.5, 153.4, 152.2, 151.8],
            'Volume': [10000, 12000, 18000, 20000, 15000, 14000],
        }, index=[
            datetime.datetime(2026, 12, 10, 9, 55, tzinfo=ist),
            datetime.datetime(2026, 12, 10, 10, 0, tzinfo=ist),
            datetime.datetime(2026, 12, 10, 10, 5, tzinfo=ist),
            datetime.datetime(2026, 12, 10, 10, 10, tzinfo=ist),
            datetime.datetime(2026, 12, 10, 10, 15, tzinfo=ist),
            datetime.datetime(2026, 12, 10, 15, 25, tzinfo=ist),
        ])

        # Up through 10:00 (only drop + unconfirmed Hammer) -> must NOT enter yet
        sig_wait = evaluate_candlestick_entry_signal(bars_confirm.iloc[:2])
        self.assertFalse(sig_wait['should_enter'])
        self.assertIn("WAIT", sig_wait['entry_pattern'])

        # Up through 10:05 (confirmed Hammer reversal above prior candle & VWAP) -> ENTER NOW @ 151.50
        sig_enter = evaluate_candlestick_entry_signal(bars_confirm.iloc[:3])
        self.assertTrue(sig_enter['should_enter'])
        self.assertEqual(sig_enter['entry_price'], 151.5)
        self.assertEqual(sig_enter['entry_pattern'], "5m_CONFIRMED_HAMMER")

        # Full replay from WAIT_CANDLE waits until 10:05 (@ 151.50), hits target 152.5 (+1) on 10:10, trails SL->151.5/+
        with patch('data_fetcher.fetch_intraday_1m_data', return_value=bars_confirm):
            res = evaluate_intraday_trade_1m(
                ticker="CONF.NS",
                entry_price=152.0,
                target_date_str=d,
                entry_time="WAIT_CANDLE",
                wait_for_candle_entry=True,
            )
        self.assertEqual(res['entry_price'], 151.5)
        self.assertEqual(res['entry_time'], "10:05")
        self.assertIn("TARGET_MET", res['exit_reason'])
        self.assertGreater(res['pnl_per_share'], 0)

        # Bearish/indecision session all day -> safely cancels order with 0 P&L
        bars_nocand = pd.DataFrame({
            'Open':   [152.0, 151.0, 150.0, 149.2],
            'High':   [152.1, 151.2, 150.2, 149.4],
            'Low':    [150.8, 149.8, 148.9, 148.0],
            'Close':  [151.0, 150.0, 149.2, 148.2],
            'Volume': [10000, 10000, 10000, 10000],
        }, index=[
            datetime.datetime(2026, 12, 10, 9, 55, tzinfo=ist),
            datetime.datetime(2026, 12, 10, 10, 5, tzinfo=ist),
            datetime.datetime(2026, 12, 10, 11, 5, tzinfo=ist),
            datetime.datetime(2026, 12, 10, 13, 50, tzinfo=ist),
        ])
        with patch('data_fetcher.fetch_intraday_1m_data', return_value=bars_nocand):
            res_cancel = evaluate_intraday_trade_1m(
                ticker="NOCAND.NS",
                entry_price=152.0,
                target_date_str=d,
                entry_time="WAIT_CANDLE",
                wait_for_candle_entry=True,
            )
        self.assertEqual(res_cancel['exit_reason'], "ORDER_CANCELLED_NO_CONFIRMATION")
        self.assertEqual(res_cancel['pnl_per_share'], 0.0)

    def test_continuous_1_second_monitoring_realtime_ticks(self):
        """
        Verify run_intraday_1m_tracker defaults to continuous 1.0-second monitoring,
        reacts to live sub-minute tick spikes (target + trailing SL exit), and saves immediately.
        """
        import inspect
        from intraday_tracker import run_intraday_1m_tracker

        sig = inspect.signature(run_intraday_1m_tracker)
        self.assertEqual(sig.parameters['interval_seconds'].default, 1.0)

        ist = ZoneInfo("Asia/Kolkata")
        date_str = "2026-12-11"
        mock_preds = [{
            'date': date_str, 'ticker': 'LIVE1S.NS', 'rank': 1,
            'starting_price': 400.0, 'target_price': 404.4, 'stop_loss': 397.2,
            'expected_gain_pct': 1.5, 'confidence_score': 94.0,
            'quantity': 62, 'invested_amount': 24800.0, 'entry_time': '10:00'
        }]
        base_bar = pd.DataFrame({
            'Open': [400.0], 'High': [401.0], 'Low': [399.5], 'Close': [400.5]
        }, index=[datetime.datetime(2026, 12, 11, 10, 5, tzinfo=ist)])

        # Simulate 1-second live price ticks:
        # Tick 1 (405.0): exceeds target 404.4 -> raises trailing SL above 400.0 (~402.4)
        # Tick 2 (401.0): pulls back below trailed SL -> immediately triggers profit-locked exit!
        # Tick 3+: market close (15:31) ends tracker cleanly
        tick_prices = iter([405.0, 401.0])
        times_seq = iter([
            datetime.datetime(2026, 12, 11, 10, 6, 0, tzinfo=ist),
            datetime.datetime(2026, 12, 11, 10, 6, 1, tzinfo=ist),
            datetime.datetime(2026, 12, 11, 15, 31, 0, tzinfo=ist),
        ])
        last_t = datetime.datetime(2026, 12, 11, 15, 31, 0, tzinfo=ist)

        class FakeDt(datetime.datetime):
            @classmethod
            def now(cls, tz=None):
                return next(times_seq, last_t)

        saved_payloads = []
        with patch('intraday_tracker.get_predictions_by_date', return_value=mock_preds):
            with patch('intraday_tracker.get_outcomes_by_date', return_value=[]):
                with patch('intraday_tracker.fetch_intraday_1m_data', return_value=base_bar):
                    with patch('intraday_tracker.fetch_live_tick_price', side_effect=lambda t: next(tick_prices, 401.0)):
                        with patch('intraday_tracker.save_outcomes', side_effect=lambda d, o: saved_payloads.append(o)):
                            with patch('intraday_tracker.send_telegram_message'):
                                with patch('intraday_tracker.datetime.datetime', FakeDt):
                                    res_status = run_intraday_1m_tracker(date_str=date_str, interval_seconds=0.01)

        self.assertEqual(res_status, "COMPLETED")
        self.assertGreater(len(saved_payloads), 0)
        final_o = saved_payloads[-1][0]
        self.assertIn("TARGET_MET_TRAILING_STOP", final_o['exit_reason'])
        self.assertGreater(final_o['exit_price'], 400.0)
        self.assertGreater(final_o['pnl_per_share'], 0.0)

if __name__ == '__main__':
    unittest.main()
