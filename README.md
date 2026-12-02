# DiffMark

A full-stack application for image and video watermarking, with experimental research code and a web interface.

## Features

- Embed and verify watermarks in images and videos.
- Optional robust watermarking endpoints that use a model checkpoint.
- User accounts and session storage backed by MongoDB.
- Research experiments and experimental extensions.

## Project structure

```text
DiffMark-main/
  guided_diffusion/       Diffusion model code
  scripts/                Training and testing scripts
  webapp/                 Flask API and web backend
diffmark-frontend/        Next.js application
experiments/              Experiment scripts
extensions/               Experimental modules
```

Datasets, experiment outputs, and pretrained model checkpoints are not included. Obtain or configure those separately if needed.

## Run locally

Prerequisites: Python 3.9 or newer, Node.js 18 or newer, and MongoDB if you need account or session features.

### 1. Start the backend

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r DiffMark-main/webapp/requirements.txt Flask-Cors pymongo numpy

export PORT=5055
export MONGO_URI=mongodb://127.0.0.1:27017
python DiffMark-main/webapp/app.py
```

The API will be available at `http://localhost:5055`. The backend defaults to a local MongoDB instance; set `MONGO_URI` to your MongoDB connection string when using another instance.

### 2. Start the frontend

In a second terminal, from the repository root:

```bash
cd diffmark-frontend
npm ci
npm run dev -- --hostname 127.0.0.1 --port 3000
```

Open `http://localhost:3000`. The local frontend configuration proxies API and file requests to the backend on port `5055`.

Check the backend health endpoint at `http://localhost:5055/api/health`.

Some robust/model-based features may also require a compatible PyTorch installation and a separately obtained checkpoint.

## Deployment

### Vercel frontend

Set the Vercel project root directory to `diffmark-frontend` and configure:

```text
NEXT_PUBLIC_API_URL=https://<your-backend-host>/api
```

The frontend configuration in `diffmark-frontend/next.config.js` also contains local `localhost:5055` rewrites for file and MongoDB routes. Update those destinations to your deployed backend before deploying.

### Backend

Host the Flask backend separately, for example on Render. Configure its root directory as `DiffMark-main/webapp`, install the dependencies, and start it with:

```bash
PORT=$PORT python app.py
```

Set `MONGO_URI` to a reachable external MongoDB service in production. Do not use `mongodb://localhost:27017` for a separately hosted backend unless MongoDB is running in that same service environment. The Flask backend handles uploads and model workloads, so it is better suited to a persistent web service than serverless functions.

## Research code

The `experiments/` and `extensions/` directories contain research and experimental code. Their dependencies and data requirements may differ from those of the web application.
