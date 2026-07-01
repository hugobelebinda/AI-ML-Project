import { useState } from "react";

function ConfidenceBar({ value, interval }) {
  if (!interval) return null;
  const { low, high } = interval;
  const range = high - low || 1;
  const markerPct = Math.min(100, Math.max(0, ((value - low) / range) * 100));

  return (
    <div className="mt-3">
      <div className="relative h-2 overflow-hidden rounded-full bg-border">
        <div
          className="absolute inset-y-0 left-0 rounded-full bg-gradient-to-r from-accent-purple to-accent-green"
          style={{ width: `${markerPct}%` }}
        />
        <div
          className="absolute top-1/2 h-3 w-3 -translate-y-1/2 rounded-full border border-white bg-accent-green"
          style={{ left: `calc(${markerPct}% - 6px)` }}
        />
      </div>
      <p className="mt-1.5 font-mono text-xs text-secondary">
        [{low} – {high}]
      </p>
    </div>
  );
}

function StatBlock({ label, value, unit, interval, hero = false }) {
  if (value == null) return null;

  return (
    <div className={hero ? "mb-4" : ""}>
      <p className="text-sm text-secondary">{label}</p>
      <p
        className={
          hero
            ? "mt-1 text-5xl font-bold tracking-tight text-white md:text-6xl"
            : "mt-0.5 text-2xl font-bold text-white"
        }
      >
        {value}{" "}
        <span
          className={
            hero
              ? "text-3xl font-semibold text-secondary md:text-4xl"
              : "text-lg font-semibold text-secondary"
          }
        >
          {unit}
        </span>
      </p>
      <ConfidenceBar value={value} interval={interval} />
    </div>
  );
}

export default function PredictionCard({ data, loading }) {
  if (loading) {
    return (
      <div className="card h-full">
        <p className="section-label-blue mb-4">Future Matchup Prediction</p>
        <div className="skeleton h-16 w-48" />
        <div className="mt-6 grid grid-cols-2 gap-4">
          <div className="skeleton h-12 w-full" />
          <div className="skeleton h-12 w-full" />
        </div>
        <div className="skeleton mt-6 h-3 w-full rounded-full" />
      </div>
    );
  }

  if (!data) {
    return (
      <div className="card flex h-full min-h-[280px] flex-col justify-center">
        <p className="section-label-blue mb-2">Future Matchup Prediction</p>
        <p className="text-secondary">Select a player to generate next-game forecasts.</p>
      </div>
    );
  }

  const { predicted_pts, predicted_ast, predicted_reb, stat_line, confidence_intervals, model_label } =
    data;
  const intervals = confidence_intervals || { pts: data.confidence_interval };

  return (
    <div className="card h-full">
      <p className="section-label-blue mb-5">Future Matchup Prediction</p>

      <StatBlock
        label="Points (PTS)"
        value={predicted_pts}
        unit="PTS"
        interval={intervals.pts}
        hero
      />

      <div className="mb-4 rounded-lg border border-border/80 bg-page/50 px-4 py-3">
        <p className="text-xs uppercase tracking-wider text-secondary">Projected stat line</p>
        <p className="mt-1 font-mono text-lg text-white">
          <span className="text-accent-blue">{stat_line?.pts ?? predicted_pts}</span>
          {" / "}
          <span className="text-accent-green">{stat_line?.ast ?? predicted_ast ?? "—"}</span>
          {" / "}
          <span className="text-accent-purple">{stat_line?.reb ?? predicted_reb ?? "—"}</span>
          {stat_line?.pra != null && (
            <span className="ml-2 text-secondary">(PRA {stat_line.pra})</span>
          )}
        </p>
      </div>

      <div className="grid grid-cols-2 gap-4 border-t border-border pt-4">
        <StatBlock
          label="Assists (AST)"
          value={predicted_ast}
          unit="AST"
          interval={intervals.ast}
        />
        <StatBlock
          label="Rebounds (REB)"
          value={predicted_reb}
          unit="REB"
          interval={intervals.reb}
        />
      </div>

      <p className="mt-6 font-mono text-xs text-secondary">
        Model:{" "}
        <span className="text-accent-blue">
          {model_label || "HistGradientBoostingRegressor"}
        </span>
      </p>
    </div>
  );
}
