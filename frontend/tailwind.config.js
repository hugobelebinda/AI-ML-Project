/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        page: "#0f171e",
        card: "#1a222a",
        border: "#2a3540",
        secondary: "#94a3b8",
        accent: {
          green: "#4ade80",
          blue: "#60a5fa",
          purple: "#a78bfa",
        },
      },
      fontFamily: {
        sans: ["Inter", "Roboto", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "Fira Code", "monospace"],
      },
    },
  },
  plugins: [],
};
