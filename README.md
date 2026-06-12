# AttendTrack — FYP

Face-recognition attendance system with FastAPI backend, Firebase Firestore, attendance forecasting (XGBoost), and automated absence email alerts.

## Requirements

- Python 3.10+
- Firebase project + service account JSON
- Flutter app (separate repo) for mobile UI

## Setup

```bash
git clone <https://github.com/OOIJIN/Face-Recognition-Backend>
cd FYP
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env — add Firebase JSON path, SMTP, PUBLIC_NOTIFICATION_BASE_URL
