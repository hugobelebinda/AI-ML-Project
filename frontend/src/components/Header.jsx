import PlayerSearch from "./PlayerSearch";

function BasketballIcon() {
  return (
    <svg viewBox="0 0 24 24" className="h-8 w-8 text-accent-green" fill="currentColor">
      <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-1 17.93c-3.95-.49-7-3.85-7-7.93 0-.62.08-1.21.21-1.79L9 15v1c0 1.1.9 2 2 2v1.93zm6.9-2.54c-.26-.81-1-1.39-1.9-1.39h-1v-3c0-.55-.45-1-1-1H8v-2h2c.55 0 1-.45 1-1V7h2c1.1 0 2-.9 2-2v-.41c2.93 1.19 5 4.06 5 7.41 0 2.08-.8 3.97-2.1 5.39z" />
    </svg>
  );
}

export default function Header({ onPlayerSelect, searchDisabled }) {
  return (
    <header className="mb-8 flex flex-col gap-6 md:flex-row md:items-center md:justify-between">
      <div className="flex items-center gap-3">
        <BasketballIcon />
        <div>
          <h1 className="text-xl font-bold text-white md:text-2xl">
            NBA Performance Sentinel
          </h1>
          <p className="font-mono text-xs text-secondary md:text-sm">
            MLOps Production Inference Pipeline
          </p>
        </div>
      </div>
      <PlayerSearch onSelect={onPlayerSelect} disabled={searchDisabled} />
    </header>
  );
}
