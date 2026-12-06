# ============================================================
# PULSETRAFFIC AI - MAIN FASTAPI APPLICATION
# ============================================================
# Registers Phase 1 and Phase 2 routers and manages the existing
# automatic ambulance assignment background worker.
# ============================================================
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .schemas.api.predict import router as prediction_router
from .schemas.api.emergency import router as emergency_router, auto_assignment_worker
from .schemas.api.emergency_traffic import router as emergency_traffic_router
from .schemas.api.emergency_prediction import router as emergency_prediction_router

from .schemas.api.emergency_facilitation import (
    router as emergency_facilitation_router,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start the 120-second auto-assignment worker and stop it on shutdown."""
    worker_task = asyncio.create_task(auto_assignment_worker())
    print("[PULSETRAFFIC] Application started.")
    print("[PULSETRAFFIC] Auto-assignment background task initiated.")
    try:
        yield
    finally:
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass
        print("[PULSETRAFFIC] Auto-assignment background task stopped.")
        print("[PULSETRAFFIC] Application shutting down.")


app = FastAPI(
    title="PulseTraffic AI",
    description="AI-Based Road Traffic Prediction for Emergency Service Facilitation",
    version="1.0.0",
    lifespan=lifespan,
)

# Prototype CORS configuration retained from the existing application.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Existing Phase 1 and Phase 2 routers are retained.
app.include_router(prediction_router)
app.include_router(emergency_router)
app.include_router(emergency_traffic_router)
app.include_router(emergency_prediction_router)
app.include_router(emergency_facilitation_router)


@app.get("/")
def root():
    """Basic application status endpoint."""
    return {"application": "PulseTraffic AI", "status": "running",
            "model": "IGSTGNN", "phase": "Phase 1 + Phase 2 Prototype"}


@app.get("/health")
def health():
    """Backend health-check endpoint."""
    return {"status": "healthy"}
