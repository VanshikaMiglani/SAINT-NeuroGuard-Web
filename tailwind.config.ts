import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: "class",
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
    "./lib/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      boxShadow: {
        clinical: "0 12px 35px rgba(11, 37, 69, 0.08)",
      },
      colors: {
        neuro: {
          ink: "#0a1f35",
          mist: "#f3f7fb",
          cyan: "#0ea5b7",
          mint: "#16a34a",
          amber: "#d97706",
          rose: "#dc2626",
        },
      },
    },
  },
  plugins: [],
};

export default config;
