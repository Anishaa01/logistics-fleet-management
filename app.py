from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, flash, redirect, render_template, request, url_for
from flask_login import (
    LoginManager,
    UserMixin,
    current_user,
    login_required,
    login_user,
    logout_user,
)
from flask_sqlalchemy import SQLAlchemy
from sklearn.cluster import OPTICS


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "optics_model.joblib"

app = Flask(__name__)
app.config["SECRET_KEY"] = "change-me-in-production"
app.config["SQLALCHEMY_DATABASE_URI"] = (
    "mysql+pymysql://root:password@localhost/logistics_db"
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

# Local development fallback for easy startup without MySQL.
if not app.config.get("SQLALCHEMY_DATABASE_URI"):
    app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{BASE_DIR / 'logistics.db'}"


db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"


class Admin(UserMixin, db.Model):
    __tablename__ = "admins"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)


class Vehicle(db.Model):
    __tablename__ = "vehicles"

    vehicle_id = db.Column(db.Integer, primary_key=True)
    vehicle_number = db.Column(db.String(30), unique=True, nullable=False)
    fuel_capacity = db.Column(db.Float, nullable=False)
    mileage = db.Column(db.Float, nullable=False)
    status = db.Column(db.String(20), nullable=False, default="Active")
    deliveries = db.relationship("Delivery", back_populates="vehicle", lazy=True)


class Driver(db.Model):
    __tablename__ = "drivers"

    driver_id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(80), nullable=False)
    phone_number = db.Column(db.String(20), nullable=False)
    license_number = db.Column(db.String(30), unique=True, nullable=False)
    experience_years = db.Column(db.Integer, nullable=False)
    deliveries = db.relationship("Delivery", back_populates="driver", lazy=True)


class Delivery(db.Model):
    __tablename__ = "deliveries"

    delivery_id = db.Column(db.Integer, primary_key=True)
    vehicle_id = db.Column(
        db.Integer, db.ForeignKey("vehicles.vehicle_id", ondelete="CASCADE"), nullable=False
    )
    driver_id = db.Column(
        db.Integer, db.ForeignKey("drivers.driver_id", ondelete="CASCADE"), nullable=False
    )
    route_distance = db.Column(db.Float, nullable=False)
    fuel_used = db.Column(db.Float, nullable=False)
    delivery_time = db.Column(db.Float, nullable=False)
    delivery_date = db.Column(db.Date, nullable=False, default=date.today)
    cluster_label = db.Column(db.Integer, nullable=True)

    vehicle = db.relationship("Vehicle", back_populates="deliveries")
    driver = db.relationship("Driver", back_populates="deliveries")


@login_manager.user_loader
def load_user(user_id: str):
    return Admin.query.get(int(user_id))


@app.route("/")
def home():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        admin = Admin.query.filter_by(username=username, password=password).first()
        if admin:
            login_user(admin)
            return redirect(url_for("dashboard"))
        flash("Invalid credentials", "danger")
    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    total_vehicles = Vehicle.query.count()
    total_drivers = Driver.query.count()
    total_deliveries = Delivery.query.count()
    avg_fuel = db.session.query(db.func.avg(Delivery.fuel_used)).scalar() or 0

    cluster_counts = (
        db.session.query(Delivery.cluster_label, db.func.count(Delivery.delivery_id))
        .group_by(Delivery.cluster_label)
        .all()
    )
    abnormal_deliveries = Delivery.query.filter_by(cluster_label=-1).all()

    return render_template(
        "dashboard.html",
        total_vehicles=total_vehicles,
        total_drivers=total_drivers,
        total_deliveries=total_deliveries,
        avg_fuel=round(avg_fuel, 2),
        cluster_counts=cluster_counts,
        abnormal_deliveries=abnormal_deliveries,
    )


@app.route("/vehicles", methods=["GET", "POST"])
@login_required
def vehicles():
    if request.method == "POST":
        vehicle = Vehicle(
            vehicle_number=request.form["vehicle_number"],
            fuel_capacity=float(request.form["fuel_capacity"]),
            mileage=float(request.form["mileage"]),
            status=request.form["status"],
        )
        db.session.add(vehicle)
        db.session.commit()
        flash("Vehicle added successfully", "success")
        return redirect(url_for("vehicles"))
    return render_template("vehicles.html", vehicles=Vehicle.query.all())


@app.route("/vehicles/<int:vehicle_id>/delete", methods=["POST"])
@login_required
def delete_vehicle(vehicle_id: int):
    vehicle = Vehicle.query.get_or_404(vehicle_id)
    db.session.delete(vehicle)
    db.session.commit()
    flash("Vehicle deleted", "warning")
    return redirect(url_for("vehicles"))


@app.route("/drivers", methods=["GET", "POST"])
@login_required
def drivers():
    if request.method == "POST":
        driver = Driver(
            name=request.form["name"],
            phone_number=request.form["phone_number"],
            license_number=request.form["license_number"],
            experience_years=int(request.form["experience_years"]),
        )
        db.session.add(driver)
        db.session.commit()
        flash("Driver added successfully", "success")
        return redirect(url_for("drivers"))
    return render_template("drivers.html", drivers=Driver.query.all())


@app.route("/deliveries", methods=["GET", "POST"])
@login_required
def deliveries():
    if request.method == "POST":
        try:
            parsed_date = datetime.strptime(request.form["delivery_date"], "%Y-%m-%d").date()
            delivery = Delivery(
                vehicle_id=int(request.form["vehicle_id"]),
                driver_id=int(request.form["driver_id"]),
                route_distance=float(request.form["route_distance"]),
                fuel_used=float(request.form["fuel_used"]),
                delivery_time=float(request.form["delivery_time"]),
                delivery_date=parsed_date,
            )
            db.session.add(delivery)
            db.session.commit()
            flash("Delivery added successfully", "success")
        except ValueError:
            flash("Invalid input in delivery form", "danger")
        return redirect(url_for("deliveries"))

    return render_template(
        "deliveries.html",
        deliveries=Delivery.query.order_by(Delivery.delivery_date.desc()).all(),
        vehicles=Vehicle.query.all(),
        drivers=Driver.query.all(),
    )


def optics_analysis() -> pd.DataFrame | None:
    data = Delivery.query.all()
    if len(data) < 3:
        return None

    df = pd.DataFrame(
        [
            {
                "delivery_id": d.delivery_id,
                "route_distance": d.route_distance,
                "fuel_used": d.fuel_used,
                "delivery_time": d.delivery_time,
            }
            for d in data
        ]
    )

    features = df[["route_distance", "fuel_used", "delivery_time"]]
    model = OPTICS(min_samples=3, xi=0.05, min_cluster_size=0.2)
    labels = model.fit_predict(features)

    # Normalize labels for deterministic dashboard semantics.
    valid = sorted([int(x) for x in set(labels) if int(x) != -1])
    remap = {old: idx for idx, old in enumerate(valid)}
    mapped_labels = np.array([remap.get(int(lbl), -1) for lbl in labels])
    df["cluster_label"] = mapped_labels

    for _, row in df.iterrows():
        delivery = Delivery.query.get(int(row["delivery_id"]))
        delivery.cluster_label = int(row["cluster_label"])

    db.session.commit()
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return df


@app.route("/run-analysis", methods=["POST"])
@login_required
def run_analysis():
    output = optics_analysis()
    if output is None:
        flash("Need at least 3 deliveries to run OPTICS analysis.", "warning")
    else:
        flash("OPTICS analysis completed and cluster labels assigned.", "success")
    return redirect(url_for("dashboard"))


@app.cli.command("init-db")
def init_db():
    db.create_all()
    if not Admin.query.filter_by(username="admin").first():
        db.session.add(Admin(username="admin", password="admin123"))
        db.session.commit()


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        if not Admin.query.filter_by(username="admin").first():
            db.session.add(Admin(username="admin", password="admin123"))
            db.session.commit()
    app.run(debug=True, host="0.0.0.0", port=5000)
