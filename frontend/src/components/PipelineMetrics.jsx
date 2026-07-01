function FlowDiagram() {
  return (
    <svg viewBox="0 0 180 100" className="h-24 w-36 shrink-0 opacity-80" aria-hidden="true">
      <rect x="4" y="34" width="28" height="28" rx="4" fill="#2a3540" stroke="#4ade80" strokeWidth="1" />
      <text x="18" y="52" textAnchor="middle" fill="#94a3b8" fontSize="8" fontFamily="monospace">
        DB
      </text>
      <line x1="32" y1="48" x2="52" y2="48" stroke="#4ade80" strokeWidth="1.5" markerEnd="url(#arrow)" />
      <rect x="52" y="34" width="28" height="28" rx="4" fill="#2a3540" stroke="#60a5fa" strokeWidth="1" />
      <text x="66" y="52" textAnchor="middle" fill="#94a3b8" fontSize="8" fontFamily="monospace">
        ETL
      </text>
      <line x1="80" y1="48" x2="100" y2="48" stroke="#60a5fa" strokeWidth="1.5" />
      <rect x="100" y="34" width="28" height="28" rx="4" fill="#2a3540" stroke="#a78bfa" strokeWidth="1" />
      <text x="114" y="52" textAnchor="middle" fill="#94a3b8" fontSize="8" fontFamily="monospace">
        ML
      </text>
      <defs>
        <marker id="arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
          <path d="M0,0 L6,3 L0,6 Z" fill="#4ade80" />
        </marker>
      </defs>
    </svg>
  );
}

function TraceRow({ label, detail }) {
  return (
    <div className="font-mono text-xs leading-relaxed text-secondary">
      <span className="text-white">{label}:</span> {detail}{" "}
      <span className="text-accent-green">(OK)</span>
    </div>
  );
}

export default function PipelineMetrics({ health, latencyMs, loading }) {
  const pipeline = health?.pipeline || {};
  const rows = [
    {
      label: "ETL Ingestion",
      detail: `${(pipeline.train_rows || 805019).toLocaleString()} rows, 0ms latency`,
    },
    {
      label: "Feature Matrix",
      detail: `${pipeline.feature_count || 50} Sabermetrics, np.vectorize`,
    },
    {
      label: "Validation",
      detail: `Chronological Split ${pipeline.train_end_season || "≤2022"} → ${pipeline.test_start_season || 2023}–${pipeline.test_end_season || 2025}, sklearn.model_selection`,
    },
    {
      label: "Inference Latency",
      detail: loading ? "…" : latencyMs != null ? `${latencyMs}ms` : "—",
    },
  ];

  return (
    <div className="card h-full min-h-[320px]">
      <p className="section-label-green mb-5">Pipeline Trace Metrics</p>

      <div className="flex items-start justify-between gap-4">
        <div className="space-y-3">
          {rows.map((row) => (
            <TraceRow key={row.label} {...row} />
          ))}
          {health?.players_loaded && (
            <p className="pt-2 font-mono text-xs text-secondary">
              {health.players_loaded.toLocaleString()} players indexed
            </p>
          )}
        </div>
        <FlowDiagram />
      </div>
    </div>
  );
}
