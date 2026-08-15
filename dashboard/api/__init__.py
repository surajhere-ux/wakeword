"""REST blueprints backing the web UI.

Each module owns one screen's worth of endpoints and is mounted under
``/api/<name>``.
"""

from dashboard.api.data import bp as data_bp
from dashboard.api.live import bp as live_bp
from dashboard.api.models import bp as models_bp
from dashboard.api.record import bp as record_bp
from dashboard.api.settings import bp as settings_bp
from dashboard.api.share import bp as share_bp
from dashboard.api.train import bp as train_bp

ALL_BLUEPRINTS = (
    live_bp,
    data_bp,
    record_bp,
    train_bp,
    models_bp,
    share_bp,
    settings_bp,
)

__all__ = ["ALL_BLUEPRINTS"]
