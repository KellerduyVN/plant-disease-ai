from app.services.model_connection import connect_model_to_dataset


def test_preliminary_model_is_connected_to_matching_dataset_contract():
    connection = connect_model_to_dataset("mobilenetv2")

    assert connection["status"] == "connected"
    assert connection["preliminary"] is True
    assert connection["class_count"] == 14
    assert connection["dataset_version"] == "pv-929f1a5bb3756eb3"
    assert connection["manifest_hash"] == "d779322c6a51fb503888d9d1a6cc5960d3f565a83e4c94f45892c05e99c4ad58"


def test_unknown_model_is_rejected_before_connection():
    connection = connect_model_to_dataset("unknown")

    assert connection["status"] == "error"
