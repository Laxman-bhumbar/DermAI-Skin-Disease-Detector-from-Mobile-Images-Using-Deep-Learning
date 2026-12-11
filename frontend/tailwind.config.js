export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: { extend: {
    colors: { ink: "#15232B", paper: "#F1F4F3", line: "#D3DBD9", teal: { DEFAULT: "#0E5A5A", dark: "#0A4343", tint: "#E0EEED" },
              amber: { DEFAULT: "#9A6212", tint: "#FBF1DC" }, danger: { DEFAULT: "#B3261E", tint: "#FBE9E7" }, ok: { DEFAULT: "#2E7D5B", tint: "#E3F2EA" }, mute: "#5B6B72" },
    fontFamily: { serif: ["Newsreader", "Georgia", "serif"], sans: ["Public Sans", "system-ui", "sans-serif"] },
  } },
  plugins: [],
};
