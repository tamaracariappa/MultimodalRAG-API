// pm2 start ecosystem.config.cjs
// Each instance is one `python -m app.worker` process running both queues.
// WORKER_PYTHON: the venv's interpreter (Windows: .venv\\Scripts\\python.exe).
// WORKER_INSTANCES: how many worker processes to run (default 1).
module.exports = {
  apps: [
    {
      name: "multimodal-rag-worker",
      script: process.env.WORKER_PYTHON || ".venv/bin/python",
      args: "-m app.worker",
      interpreter: "none",
      cwd: __dirname,
      exec_mode: "fork",
      instances: Number(process.env.WORKER_INSTANCES || 1),
      autorestart: true,
      kill_timeout: 30000, // SIGINT first: running jobs get 30 s to finish
      env: { PYTHONUNBUFFERED: "1" },
    },
  ],
};
