import { useEffect, useRef, useState } from "react";
import { fetchPlayers } from "../api/client";

export default function PlayerSearch({ onSelect, disabled }) {
  const [query, setQuery] = useState("");
  const [suggestions, setSuggestions] = useState([]);
  const [open, setOpen] = useState(false);
  const wrapperRef = useRef(null);

  useEffect(() => {
    if (!query.trim()) {
      setSuggestions([]);
      return;
    }

    const timer = setTimeout(async () => {
      try {
        const { players } = await fetchPlayers(query);
        setSuggestions(players.slice(0, 8));
        setOpen(true);
      } catch {
        setSuggestions([]);
      }
    }, 200);

    return () => clearTimeout(timer);
  }, [query]);

  useEffect(() => {
    function handleClickOutside(event) {
      if (wrapperRef.current && !wrapperRef.current.contains(event.target)) {
        setOpen(false);
      }
    }
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  function handleSelect(name) {
    setQuery(name);
    setOpen(false);
    onSelect(name);
  }

  return (
    <div ref={wrapperRef} className="relative w-full max-w-sm">
      <div className="flex items-center rounded-full border border-border bg-card px-4 py-2.5">
        <input
          type="text"
          value={query}
          disabled={disabled}
          onChange={(e) => setQuery(e.target.value)}
          onFocus={() => suggestions.length && setOpen(true)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && suggestions[0]) handleSelect(suggestions[0]);
          }}
          placeholder="Search Player..."
          className="w-full bg-transparent text-sm text-white placeholder-secondary outline-none"
        />
        <svg
          className="ml-2 h-4 w-4 shrink-0 text-secondary"
          fill="none"
          viewBox="0 0 24 24"
          stroke="currentColor"
        >
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth={2}
            d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z"
          />
        </svg>
      </div>

      {open && suggestions.length > 0 && (
        <ul className="absolute z-50 mt-2 w-full overflow-hidden rounded-xl border border-border bg-card shadow-xl">
          {suggestions.map((name) => (
            <li key={name}>
              <button
                type="button"
                onClick={() => handleSelect(name)}
                className="w-full px-4 py-2.5 text-left text-sm text-white hover:bg-border/40"
              >
                {name}
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
