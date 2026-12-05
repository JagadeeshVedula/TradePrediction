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
    TRAILING_SL_PUSH_INR, TRAILING_SL_STEP_INR, MIN_AI_CONFIDENCE_THRESHOLD
)
from data_fetcher import evaluate_intraday_trade_1m, fetch_latest_ticker_features, FEATURE_COLUMNS
from reporter import generate_morning_report_markdown, generate_evening_report_markdown
from database import save_predictions, get_predictions_by_date, save_outcomes, get_outcomes_by_date
from ml_model import TechStockPredictor
from main import run_morning_mode, run_evening_mode, run_full_cycle_mode
from market_calendar import is_market_holiday, get_next_trading_day, format_market_holiday_message

class TestTrailingStopLossAndPipeline(unittest.TestCase):

    def test_top_n_is_2_and_threshold_95(self):
        """Verify Top 2 picks, >95% confidence threshold, and +1 target / +1 trailing SL config."""
        self.assertEqual(TOP_N_PREDICTIONS, 2)
        self.assertEqual(MIN_AI_CONFIDENCE_THRESHOLD, 95.0)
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

    def test_ai_not_confident_when_below_95_threshold(self):
        """
        Verify that if fewer than 2 stocks achieve >95% confidence,
        the system responds with 'AI is not confident for todays market'.
        """
        predictor = TechStockPredictor()
        dummy_features = {col: 1.0 for col in FEATURE_COLUMNS}
        sub_95_picks = [
            {'ticker': 'WIPRO.NS', 'starting_price': 420.0, 'expected_gain_pct': 2.0, 'confidence_score': 94.0},
            {'ticker': 'NTPC.NS', 'starting_price': 350.0, 'expected_gain_pct': 1.8, 'confidence_score': 92.5}
        ]
        with patch('ml_model.analyze_and_rank_predictions_with_gemini', return_value=sub_95_picks):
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

    def test_ai_confident_when_stocks_above_95_threshold(self):
        """
        Verify that stocks with >95% confidence are successfully accepted and ranked.
        """
        dummy_features = {col: 1.0 for col in FEATURE_COLUMNS}
        high_conf_picks = [
            {'ticker': 'TATASTEEL.NS', 'starting_price': 150.0, 'expected_gain_pct': 2.5, 'confidence_score': 96.5},
            {'ticker': 'BEL.NS', 'starting_price': 280.0, 'expected_gain_pct': 2.2, 'confidence_score': 95.8}
        ]
        predictor = TechStockPredictor()
        with patch('ml_model.analyze_and_rank_predictions_with_gemini', return_value=high_conf_picks):
            with patch('ml_model.get_market_context_summary', return_value={'overall_tone': 'BULLISH'}):
                with patch('ml_model.fetch_stock_specific_news', return_value=[]):
                    with patch('ml_model.fetch_latest_ticker_features', return_value={'starting_price': 150.0, 'features': dummy_features}):
                        with patch.object(predictor, 'model_rf', MagicMock(predict=MagicMock(return_value=[2.0]))):
                            with patch.object(predictor, 'model_gb', MagicMock(predict=MagicMock(return_value=[2.0]))):
                                with patch.object(predictor, 'scaler', MagicMock(transform=MagicMock(return_value=[[1]*len(FEATURE_COLUMNS)]))):
                                    picks = predictor.predict_top_5_gainers(['TATASTEEL.NS', 'BEL.NS'])

        self.assertEqual(len(picks), 2)
        self.assertEqual(picks[0]['ticker'], 'TATASTEEL.NS')
        self.assertGreater(picks[0]['confidence_score'], 95.0)
        self.assertGreater(picks[1]['confidence_score'], 95.0)

    def test_evening_mode_no_predictions_does_not_mutate_or_rerun_morning(self):
        """
        Verify that when evening mode runs for a date with no morning predictions,
        it cleanly reports that no morning predictions were found,
        and NEVER mutates date_str to an older date or executes morning prediction.
        """
        date_str = "2026-12-31"  # Future date with no predictions
        with patch('main.run_morning_mode') as mock_morning:
            msg = run_evening_mode(date_str, send_telegram=False)
            mock_morning.assert_not_called()
            self.assertIn("No morning predictions were recorded for 2026-12-31", msg)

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

        # 50 daily bars ending today with Open=150.00 and partial 45-min volume=150k (avg full day=1M)
        dates = pd.date_range(end="2026-12-04", periods=50, freq="B")
        daily_df = pd.DataFrame({
            'Open': [148.0] * 49 + [150.0],
            'High': [151.0] * 49 + [155.0],
            'Low': [147.0] * 49 + [149.8],
            'Close': [149.0] * 49 + [154.0],
            'Volume': [1000000.0] * 49 + [150000.0],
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
            'Volume': [60000.0, 45000.0, 45000.0],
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
        # 45 minutes into 375-min day: 150k * (375/45) = 1.25M vs 1M 20-day avg => ratio > 1.0
        self.assertGreater(res['features']['volume_ratio'], 1.0)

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

if __name__ == '__main__':
    unittest.main()
