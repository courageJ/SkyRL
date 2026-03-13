import pytest
from skyrl.train.utils.tracking import Tracking

def test_otel_tracking_init():
    # Verify we can initialize without crashing
    try:
        tracker = Tracking(project_name="test_proj", experiment_name="test_exp", backends=["otel"])
        assert "otel" in tracker.logger
    except Exception as e:
         pytest.fail(f"Failed to initialize OTel tracking: {e}")

def test_otel_tracking_log():
    tracker = Tracking(project_name="test_proj", experiment_name="test_exp", backends=["otel"])
    
    # Dummy data
    data = {
        "generate/avg_num_tokens": 10.5,
        "reward/avg_raw_reward": 1.2,
        "loss/avg_kl": 0.01,
        "unmapped/metric": 42.0
    }
    
    try:
        tracker.log(data, step=1)
        tracker.finish()
    except Exception as e:
        pytest.fail(f"Failed to log with OTel tracking: {e}")
