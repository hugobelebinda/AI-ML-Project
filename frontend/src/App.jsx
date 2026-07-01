import { useCallback, useEffect, useState } from "react";
import { fetchHealth } from "./api/client";
import AnalyticsChart from "./components/AnalyticsChart";
import Header from "./components/Header";
import PipelineMetrics from "./components/PipelineMetrics";
import PlayerProfile from "./components/PlayerProfile";
import PredictionCard from "./components/PredictionCard";
import { usePrediction } from "./hooks/usePrediction";

export default function App() {
  const { data, loading, error, latencyMs, predict } = usePrediction();
  const [health, setHealth] = useState(null);

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  const handlePlayerSelect = useCallback(
    (name) => {
      predict(name);
    },
    [predict]
  );

  return (
    <div className="min-h-screen bg-page px-4 py-6 md:px-8 md:py-8">
      <div className="mx-auto max-w-7xl">
        <Header onPlayerSelect={handlePlayerSelect} searchDisabled={loading} />

        {error && (
          <div className="mb-6 rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
            {error}
          </div>
        )}

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <PlayerProfile data={data} loading={loading} />
          <PredictionCard data={data} loading={loading} />
          <AnalyticsChart data={data} loading={loading} />
          <PipelineMetrics health={health} latencyMs={latencyMs} loading={loading} />
        </div>
      </div>
    </div>
  );
}
