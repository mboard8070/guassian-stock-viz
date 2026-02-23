const express = require("express");
const { execFile } = require("child_process");
const path = require("path");

const app = express();
const PORT = process.env.PORT || 3001;

app.use(express.static(path.join(__dirname, "public")));

app.get("/api/stock", (req, res) => {
  const ticker = req.query.ticker || "AAPL";
  const period = req.query.period || "1y";
  const interval = req.query.interval || "1d";

  const scriptPath = path.join(__dirname, "fetch_stock.py");

  execFile(
    "python3",
    [scriptPath, ticker, period, interval],
    { timeout: 30000 },
    (error, stdout, stderr) => {
      if (error) {
        console.error("Python error:", stderr || error.message);
        return res.status(500).json({ error: "Failed to fetch stock data" });
      }

      try {
        const data = JSON.parse(stdout);
        if (data.error) {
          return res.status(404).json(data);
        }
        res.json(data);
      } catch (parseErr) {
        console.error("JSON parse error:", parseErr.message);
        res.status(500).json({ error: "Invalid response from data fetcher" });
      }
    }
  );
});

app.get("/api/predict", (req, res) => {
  const ticker = req.query.ticker || "AAPL";
  const period = req.query.period || "2y";
  const days = req.query.days || "30";

  const scriptPath = path.join(__dirname, "predict_stock.py");

  execFile(
    "python3",
    [scriptPath, ticker, period, days],
    { timeout: 60000 },
    (error, stdout, stderr) => {
      if (error) {
        console.error("Predict error:", stderr || error.message);
        return res.status(500).json({ error: "Prediction failed" });
      }

      try {
        const data = JSON.parse(stdout);
        if (data.error) {
          return res.status(404).json(data);
        }
        res.json(data);
      } catch (parseErr) {
        console.error("JSON parse error:", parseErr.message);
        res.status(500).json({ error: "Invalid prediction response" });
      }
    }
  );
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`Gaussian Stock Viz running at http://0.0.0.0:${PORT}`);
});
