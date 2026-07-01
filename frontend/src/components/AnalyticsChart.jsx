import { useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const STAT_CONFIG = {
  pts: { key: "pts", label: "PTS", color: "#60a5fa", gradient: "ptsGradient" },
  ast: { key: "ast", label: "AST", color: "#4ade80", gradient: "astGradient" },
  reb: { key: "reb", label: "REB", color: "#a78bfa", gradient: "rebGradient" },
};

function formatAxisDate(isoDate) {
  const date = new Date(`${isoDate}T12:00:00`);
  return date.toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

function seasonSubtitle(data) {
  const count = data.historical_games_count ?? data.historical_scoring?.length ?? 0;
  if (data.historical_season_label) {
    return `${data.historical_season_label} season · ${count} games`;
  }
  return `Last ${count} games`;
}

function predictedValue(data, stat) {
  if (stat === "pts") return data.predicted_pts;
  if (stat === "ast") return data.predicted_ast;
  if (stat === "reb") return data.predicted_reb;
  return null;
}

export default function AnalyticsChart({ data, loading }) {
  const [activeStat, setActiveStat] = useState("pts");

  if (loading) {
    return (
      <div className="card h-full min-h-[360px]">
        <p className="section-label-blue mb-4">Performance Trend</p>
        <div className="skeleton h-[300px] w-full rounded-lg" />
      </div>
    );
  }

  if (!data?.historical_scoring?.length) {
    return (
      <div className="card flex h-full min-h-[360px] flex-col justify-center">
        <p className="section-label-blue mb-2">Performance Trend</p>
        <p className="text-secondary">Historical chart appears after prediction.</p>
      </div>
    );
  }

  const config = STAT_CONFIG[activeStat];
  const chartData = data.historical_scoring.map((game) => ({
    label: formatAxisDate(game.date),
    value: game[config.key] ?? game.pts,
    date: game.date,
    game: game.game,
  }));

  const predicted = predictedValue(data, activeStat);
  const values = chartData.map((d) => d.value).filter((v) => v != null);
  const yMin = Math.min(...values, predicted ?? 0) - 2;
  const yMax = Math.max(...values, predicted ?? 0) + 2;
  const showDots = chartData.length <= 20;
  const tickInterval = chartData.length > 40 ? Math.floor(chartData.length / 8) : "preserveStartEnd";

  return (
    <div className="card h-full min-h-[360px]">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="section-label-blue">Performance Trend</p>
          <p className="mt-1 text-sm text-secondary">Historical vs. Predicted</p>
          <p className="mt-0.5 text-xs text-secondary/80">{seasonSubtitle(data)}</p>
        </div>
        <div className="flex rounded-lg border border-border p-0.5">
          {Object.entries(STAT_CONFIG).map(([key, stat]) => (
            <button
              key={key}
              type="button"
              onClick={() => setActiveStat(key)}
              className={`rounded-md px-3 py-1 text-xs font-medium transition ${
                activeStat === key
                  ? "bg-border text-white"
                  : "text-secondary hover:text-white"
              }`}
            >
              {stat.label}
            </button>
          ))}
        </div>
      </div>

      <div className="mt-3 flex gap-4 text-xs">
        <span className="flex items-center gap-1.5" style={{ color: config.color }}>
          <span
            className="inline-block h-2.5 w-2.5 rounded-sm"
            style={{ backgroundColor: config.color }}
          />
          Actual {config.label}
        </span>
        <span className="flex items-center gap-1.5 text-accent-green">
          <span className="inline-block w-4 border-t-2 border-dashed border-accent-green" />
          AI Predicted
        </span>
      </div>

      <div className="mt-4 h-[300px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartData} margin={{ top: 10, right: 24, left: -10, bottom: 4 }}>
            <defs>
              <linearGradient id={config.gradient} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={config.color} stopOpacity={0.45} />
                <stop offset="100%" stopColor={config.color} stopOpacity={0.05} />
              </linearGradient>
            </defs>
            <CartesianGrid stroke="#2a3540" strokeDasharray="3 3" vertical={false} />
            <XAxis
              dataKey="label"
              tick={{ fill: "#94a3b8", fontSize: 10 }}
              axisLine={{ stroke: "#2a3540" }}
              tickLine={false}
              interval={tickInterval}
              minTickGap={24}
            />
            <YAxis
              domain={[yMin, yMax]}
              tick={{ fill: "#94a3b8", fontSize: 11 }}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip
              contentStyle={{
                background: "#1a222a",
                border: "1px solid #2a3540",
                borderRadius: "8px",
                color: "#fff",
              }}
              formatter={(value) => [`${value} ${config.label}`, "Actual"]}
              labelFormatter={(_, payload) => {
                const point = payload?.[0]?.payload;
                if (!point) return "";
                return point.game
                  ? `Game ${point.game} · ${point.date}`
                  : point.date;
              }}
            />
            <Area
              type="monotone"
              dataKey="value"
              stroke={config.color}
              strokeWidth={chartData.length > 40 ? 1.5 : 2.5}
              fill={`url(#${config.gradient})`}
              dot={showDots ? { r: 3, fill: config.color, strokeWidth: 0 } : false}
              activeDot={{ r: 5, fill: config.color }}
            />
            {predicted != null && (
              <ReferenceLine
                y={predicted}
                stroke="#4ade80"
                strokeDasharray="6 4"
                strokeWidth={2}
                label={{
                  value: `AI Predicted (${predicted})`,
                  position: "insideTopRight",
                  fill: "#4ade80",
                  fontSize: 11,
                }}
              />
            )}
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
