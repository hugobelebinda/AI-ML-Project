import { useCallback, useState } from "react";
import { fetchPredict } from "../api/client";

export function usePrediction() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [latencyMs, setLatencyMs] = useState(null);

  const predict = useCallback(async (playerName) => {
    if (!playerName) return;
    setLoading(true);
    setError(null);
    const start = performance.now();
    try {
      const result = await fetchPredict(playerName, false);
      setData(result);
      setLatencyMs(Math.round(performance.now() - start));
    } catch (err) {
      setData(null);
      setError(err.message);
      setLatencyMs(null);
    } finally {
      setLoading(false);
    }
  }, []);

  const reset = useCallback(() => {
    setData(null);
    setError(null);
    setLatencyMs(null);
  }, []);

  return { data, loading, error, latencyMs, predict, reset };
}
