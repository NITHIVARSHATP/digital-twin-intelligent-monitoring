import { useEffect, useState } from "react";
import { defaultMotorApi, MotorApiError } from "../../services/motorApi";
import type { AssessmentResponse, ForecastResponse } from "../../types/motorTwin";

interface Props { streamId: string | null; technical: boolean; }
interface ForecastCardProps { feature: ForecastResponse["feature"]; title: string; streamId: string | null; technical: boolean; }

export function ForecastingDashboard({ streamId, technical }: Props) {
  return <section className="forecast-workspace">
    <header className="forecast-intro"><div><span className="section-kicker">PHASE 12 · STAGE B MODELS</span><h3>Short-horizon vibration forecasting</h3><p>Forecasts are statistical trend projections from the selected stream, not fault diagnoses or Remaining Useful Life.</p></div><span className="forecast-horizon-badge">5 steps · 500 ms</span></header>
    <div className="forecast-grid"><ForecastCard feature="vibration_rms" title="Vibration RMS Forecast" streamId={streamId} technical={technical}/><ForecastCard feature="vibration_peak_abs" title="Vibration Peak Forecast" streamId={streamId} technical={technical}/></div>
    <EvaluationSummary technical={technical}/>
  </section>;
}

function ForecastCard({ feature, title, streamId, technical }: ForecastCardProps) {
  const [history, setHistory] = useState<AssessmentResponse[]>([]);
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    if (!streamId) { setHistory([]); setForecast(null); setError("Select a stream to run a forecast from its recorded windows."); return; }
    setLoading(true); setError(null); setForecast(null);
    Promise.all([defaultMotorApi.getMotorHistory(streamId, 25), defaultMotorApi.getStreamForecast(streamId, feature)]).then(([historyResponse, result]) => {
      if (cancelled) return;
      const items = historyResponse.items.filter((item) => item.telemetry && Number.isFinite(item.telemetry[feature]));
      setHistory(items); setForecast(result);
    }).catch((err: unknown) => {
      if (!cancelled) setError(err instanceof MotorApiError ? err.message : "Forecast is currently unavailable.");
    }).finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [feature, streamId]);
  return <article className="forecast-panel"><div className="forecast-panel-head"><div><span className="section-kicker">{feature === "vibration_rms" ? "UNCALIBRATED RMS" : "UNCALIBRATED PEAK"}</span><h4>{title}</h4></div>{forecast && <span className="forecast-model-chip">{technical ? forecast.model_name === "persistence" ? "Persistence" : forecast.model_name === "moving_average_5" ? "Moving Average k=5" : forecast.model_name : "Short-term trend estimate"}</span>}</div>
    {loading ? <div className="trend-empty">Loading recorded history and forecast…</div> : error ? <div className="trend-empty forecast-error" role="status">{technical ? error : "A forecast is not available for this stream right now. Check that it has enough recorded data, then try again."}</div> : forecast ? <><ForecastChart actual={history.map((item) => item.telemetry![feature])} forecast={forecast}/><div className="forecast-meta">{technical ? <><span>History: {history.length} recorded windows</span><span>Horizon: {forecast.horizon_steps.length} × 100 ms</span><span>Input: {forecast.lookback_windows} windows</span></> : <span>Forecast horizon: {forecast.horizon_steps.length * 100} ms</span>}</div><p className="forecast-note">{technical ? forecast.early_warning.warning_message : "The shaded band shows forecast uncertainty. Use this as a short-term trend reference only."}</p></> : null}
  </article>;
}

function ForecastChart({ actual, forecast }: { actual: number[]; forecast: ForecastResponse }) {
  const count = actual.length + forecast.predicted.length;
  const values = [...actual, ...forecast.lower_band, ...forecast.upper_band];
  const min = Math.min(...values), max = Math.max(...values), span = max - min || 1;
  const x = (i: number) => 24 + i * 552 / Math.max(1, count - 1);
  const y = (v: number) => 160 - (v - min) * 130 / span;
  const actualPoints = actual.map((value, index) => `${x(index)},${y(value)}`).join(" ");
  const forecastPoints = [actual[actual.length - 1], ...forecast.predicted].map((value, index) => `${x(actual.length - 1 + index)},${y(value)}`).join(" ");
  const upperPoints = forecast.upper_band.map((value, index) => `${x(actual.length + index)},${y(value)}`);
  const lowerPoints = forecast.lower_band.map((_, index) => `${x(actual.length + forecast.lower_band.length - 1 - index)},${y(forecast.lower_band[forecast.lower_band.length - 1 - index])}`);
  const band = [...upperPoints, ...lowerPoints].join(" ");
  return <><svg className="forecast-chart" viewBox="0 0 600 190" role="img" aria-label={`${forecast.feature} recorded values and forecast with uncertainty interval`}><line x1={x(actual.length - 1)} y1="18" x2={x(actual.length - 1)} y2="166" className="forecast-boundary"/><polygon points={band} className="forecast-band"/><polyline points={actualPoints} className="forecast-actual"/><polyline points={forecastPoints} className="forecast-prediction"/></svg><div className="forecast-chart-labels"><span>Recorded windows</span><span>Forecast boundary</span><span>Future steps · +{forecast.horizon_steps.length * 100} ms</span></div><div className="forecast-legend"><span><i className="actual-key"/> Actual</span><span><i className="predicted-key"/> Predicted</span><span><i className="interval-key"/> Uncertainty interval</span></div></>;
}

function EvaluationSummary({ technical }: { technical: boolean }) {
  return <section className="forecast-evaluation"><div className="section-heading"><div><span className="section-kicker">VERIFIED EVALUATION REPORT</span><h3>Model evaluation &amp; uncertainty</h3></div><span className="model-note">80% nominal interval target</span></div>{technical ? <div className="evaluation-grid"><EvaluationCard title="Vibration RMS" model="Persistence" mae="0.2848" rmse="0.9880" coverage="19.34%"/><EvaluationCard title="Vibration Peak Abs" model="Moving Average k=5" mae="1.6898" rmse="5.8790" coverage="70.79%"/></div> : <div className="evaluation-grid"><article className="evaluation-card"><div><span>Vibration RMS</span><strong>Uncertainty interval below target</strong></div><p>Observed holdout coverage was well below the 80% target. Treat this estimate cautiously.</p></article><article className="evaluation-card"><div><span>Vibration peak</span><strong>Uncertainty interval below target</strong></div><p>Observed holdout coverage was below the 80% target. Treat this estimate cautiously.</p></article></div>}<p className="evaluation-caveat">Both holdout uncertainty coverage results are below the nominal 80% target. Forecasts are short-horizon trend estimates in uncalibrated stored dataset units. They do not establish reliable early fault prediction and are not Remaining Useful Life estimates.</p>{technical && <p className="evaluation-method">Evaluation uses chronological, recording-separated train/validation/holdout splits; uncertainty intervals use empirical validation residual quantiles. Holdout data reflects distribution shift under 5V operation.</p>}{!technical && <p className="evaluation-method">Treat intervals cautiously: their observed holdout coverage was below target.</p>}</section>;
}

function EvaluationCard({ title, model, mae, rmse, coverage }: { title: string; model: string; mae: string; rmse: string; coverage: string }) {
  return <article className="evaluation-card"><div><span>{title}</span><strong>{model}</strong></div><dl><div><dt>Validation MAE</dt><dd>{mae}</dd></div><div><dt>Validation RMSE</dt><dd>{rmse}</dd></div><div><dt>Holdout coverage</dt><dd className="coverage-low">{coverage}</dd></div></dl></article>;
}
