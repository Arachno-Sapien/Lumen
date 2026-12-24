"""Lumen. Importing any part of it first switches off usage reports built into the libraries it uses."""

import os

# They have to be set before the libraries load. OpenVINO's reached Google Analytics on every start until this was found
# (docs/05). ONNX Runtime's documentation describes reports to Microsoft, though the pinned version made no connection.
os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
