const API_BASE = "/api";

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.detail || `Request failed (${response.status})`);
  }
  return response.json();
}

export function fetchPlayers(query = "") {
  const params = query ? `?q=${encodeURIComponent(query)}` : "";
  return request(`/players${params}`);
}

export function fetchPredict(player, refresh = false) {
  const params = new URLSearchParams({
    player,
    refresh: String(refresh),
  });
  return request(`/predict?${params}`);
}

export function fetchHealth() {
  return request("/health");
}
