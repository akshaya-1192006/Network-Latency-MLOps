from fastapi.testclient import TestClient
from api.main import app

client=TestClient(app)

def payload(**overrides):
    data={
        "record_id":"TEST_001","concurrent_sessions":500,"uplink_utilization":75,
        "available_capacity":500,"packet_loss":2.0,"background_traffic":150,
        "access_point_load":65,"redundancy_available":1,"exam_session":1
    }
    data.update(overrides)
    return data

def test_health():
    r=client.get("/health")
    assert r.status_code==200
    assert r.json()["status"]=="healthy"

def test_valid_prediction():
    r=client.post("/predict",json=payload())
    assert r.status_code==200
    assert r.json()["prediction"] in [0,1]
    assert r.json()["result"] in ["Latency Breach Risk","Network Stable"]

def test_invalid_packet_loss():
    r=client.post("/predict",json=payload(packet_loss=9))
    assert r.status_code==422

def test_invalid_capacity():
    r=client.post("/predict",json=payload(available_capacity=0))
    assert r.status_code==422
