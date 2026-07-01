function initials(name) {
  return name
    .split(" ")
    .map((part) => part[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();
}

function positionLabel(pos) {
  const map = { G: "Guard", F: "Forward", C: "Center", UNK: "Player" };
  return map[pos] || pos;
}

export default function PlayerProfile({ data, loading }) {
  if (loading) {
    return (
      <div className="card h-full">
        <p className="section-label-green mb-4">Player Profile</p>
        <div className="flex gap-4">
          <div className="skeleton h-20 w-20 rounded-xl" />
          <div className="flex-1 space-y-3">
            <div className="skeleton h-6 w-48" />
            <div className="skeleton h-4 w-36" />
          </div>
        </div>
        <div className="mt-6 space-y-2">
          <div className="skeleton h-4 w-full" />
          <div className="skeleton h-4 w-3/4" />
          <div className="skeleton h-4 w-2/3" />
        </div>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="card flex h-full min-h-[280px] flex-col justify-center">
        <p className="section-label-green mb-2">Player Profile</p>
        <p className="text-secondary">Search a player to view profile metrics.</p>
      </div>
    );
  }

  const { player, profile, true_shooting_pct } = data;
  const tsDisplay = (true_shooting_pct * 100).toFixed(1);

  return (
    <div className="card h-full">
      <p className="section-label-green mb-5">Player Profile</p>

      <div className="flex items-start gap-4">
        <div className="flex h-20 w-20 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-accent-blue/30 to-accent-purple/30 text-xl font-bold text-white">
          {initials(player)}
        </div>
        <div>
          <h2 className="text-2xl font-bold text-white">{player}</h2>
          <p className="mt-1 text-sm text-secondary">
            {positionLabel(profile?.position)} • {profile?.team || "—"}
          </p>
        </div>
      </div>

      <div className="mt-6">
        <p className="font-mono text-xs text-secondary">
          Advanced Form Metrics (NumPy):
        </p>
        <ul className="mt-3 space-y-2 font-mono text-sm">
          <li className="text-white">
            True Shooting:{" "}
            <span className="text-accent-green">{tsDisplay}%</span>{" "}
            <span className="text-secondary">(np.float64)</span>
          </li>
          <li className="text-white">
            Usage Rate:{" "}
            <span className="text-accent-green">{profile?.usage_rate ?? "—"}%</span>
          </li>
          <li className="text-white">
            Safety Index:{" "}
            <span className="text-accent-green">{profile?.safety_index ?? "—"}</span>
          </li>
        </ul>
      </div>
    </div>
  );
}
