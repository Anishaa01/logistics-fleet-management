# Intelligent Logistics and Fleet Management System

A Flask + MySQL web platform for managing vehicles, drivers, and deliveries with ML-based delivery performance clustering using OPTICS.

## Features
- Admin authentication and session handling
- Vehicle CRUD (add/list/delete)
- Driver management (add/list)
- Delivery data entry with vehicle-driver assignment
- Dashboard with totals, average fuel usage, cluster chart, and abnormal delivery table
- Machine learning analysis endpoint that applies OPTICS on:
  - route_distance
  - fuel_used
  - delivery_time

## Tech Stack
- Flask, Flask-SQLAlchemy, Flask-Login
- MySQL (PyMySQL driver)
- Pandas, NumPy, scikit-learn (OPTICS)
- Bootstrap + Chart.js

## Setup
1. Create a Python virtual environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create MySQL DB:
   ```sql
   CREATE DATABASE logistics_db;
   ```
3. Update DB URI in `app.py` if needed.
4. Initialize and run:
   ```bash
   flask --app app.py init-db
   python app.py
   ```

Default admin credentials: `admin / admin123`.

## Workflow
1. Login as admin.
2. Add vehicles and drivers.
3. Add deliveries.
4. Click **Run Analysis** in dashboard.
5. Review cluster labels and abnormal (outlier) deliveries.
