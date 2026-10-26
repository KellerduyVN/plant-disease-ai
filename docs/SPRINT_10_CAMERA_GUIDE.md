# Sprint 10 — Camera and upload demo guide

`src/inference/streamlit_demo.py` is an optional responsive Streamlit demonstration. The existing product UI remains in `app/`; its integration is owned by Antigravity, so this guide does not claim the two frontends have been merged. The demo requires a real completed run; it shows a `REVIEW_REQUIRED` warning for preliminary checkpoints and never promotes the contract. Smoke-only, missing, malformed, and checksum-invalid checkpoints are not selectable.

## Install and run on a laptop

Use the project's Python environment with Streamlit and the project inference dependencies. For real-time browser camera support, install the optional WebRTC component separately (the shared `requirements.txt` is unchanged):

```powershell
python -m pip install streamlit-webrtc
$env:PLANT_DISEASE_RUNS_DIR = "C:\Project\plant-disease-ai\artifacts\runs"
python -m streamlit run src/inference/streamlit_demo.py
```

Open `http://localhost:8501`. Browsers treat localhost as a secure context for camera access. The Streamlit-WebRTC component displays **Bắt đầu camera / Dừng camera** controls. Select front/webcam or rear camera when the browser/device supports the requested `facingMode`. If permission is denied, allow camera access in the browser's site settings and reload. If no device is found, check OS camera privacy permissions and close other applications that may be using the camera.

Upload mode accepts JPG/JPEG, PNG and WebP, including drag-and-drop, and shows an EXIF-corrected RGB preview. It runs one prediction after the user clicks **Nhận diện ảnh**. The uploaded bytes and preview are kept in process/session memory only; the demo does not write input images to disk.

## Access from an Android or iPhone on the same LAN

The phone browser requires HTTPS for a camera page hosted on another device. A plain `http://<laptop-LAN-IP>:8501` page is not sufficient for browser camera APIs. Use a certificate trusted by the phone whose subject alternative name covers the laptop LAN address or local DNS name. Streamlit supports `server.sslCertFile` and `server.sslKeyFile` for local TLS:

```powershell
$env:PLANT_DISEASE_RUNS_DIR = "C:\Project\plant-disease-ai\artifacts\runs"
python -m streamlit run src/inference/streamlit_demo.py `
  --server.address 0.0.0.0 `
  --server.port 8501 `
  --server.sslCertFile "C:\certs\plant-ai-lan.pem" `
  --server.sslKeyFile "C:\certs\plant-ai-lan-key.pem"
```

Then open `https://<laptop-LAN-IP>:8501` on the phone while both devices are on the same trusted Wi-Fi. Trust the certificate on the phone first; browsers may refuse camera use on an untrusted TLS page. Allow the app through Windows Firewall only for the private LAN profile if prompted. Do not configure router port forwarding, public tunnels, or cloud relay for this local demo. The WebRTC configuration explicitly uses an empty ICE server list so it does not contact an external STUN/TURN service. If direct local WebRTC is blocked by the network/firewall, use the upload mode or resolve the local network rule rather than opening the service publicly.

On the phone, choose **Camera laptop / điện thoại**, select **Sau (ưu tiên điện thoại)** or **Trước / webcam**, then tap **Bắt đầu camera** and grant permission. Rear/front selection is an ideal browser constraint; devices may ignore it or provide only one camera. Tap **Chụp ảnh và nhận diện** for a single frame or enable **Nhận diện liên tục**.

## Continuous inference behavior

The requested browser stream is capped at 15 video frames per second and 640×480 ideal resolution. Inference runs asynchronously at most once every 0.4 seconds (2.5 predictions/second), one model call at a time. The worker holds a single pending frame; a newer frame replaces an older pending frame while inference is busy. The UI reports actual recent completed-inference FPS and per-call latency; this is not the camera's video FPS. The camera is stopped by the component's stop control and the worker is closed when the track ends or the user switches to upload mode.

The app reports top-3 classes, model metadata, score, latency and measured throughput. A Vietnamese label is shown only if `PLANT_DISEASE_CLASS_NAMES_VI` points to a JSON mapping that covers exactly every class in the selected checkpoint with nonempty strings. The repository currently has no such validated translation table, so the original class name is retained for comparison. Low score, small top-1/top-2 margin, low resolution and blur raise heuristic warnings; none of these checks reliably detects every out-of-domain image, and softmax scores are not calibrated probabilities.

No checkpoints currently exist in the inspected workspace. The demo therefore reports that a real completed checkpoint is missing and will not fall back to random initialization. Start the demo after downloading a complete run folder containing its model, metadata, history, metrics and checksum file. The model choice uses the class mapping and preprocessing recorded with that run.

## Import a released checkpoint into the existing app's model directory

After a canonical run has passed its release checks, download the complete run directory. Validate and copy only its validation-selected `best_model.keras` plus matching `class_names.json` into `artifacts/models/<model>/`; the importer refuses preliminary runs and existing destinations, and validates both checkpoint hashes before copying:

```powershell
python scripts/validate_model_artifact.py --help
python scripts/import_model_artifact.py --run-dir artifacts/runs/<completed-run-id>
```

For a normal run the expected destinations are `artifacts/models/cnn/cnn.keras` and `artifacts/models/mobilenetv2/mobilenetv2.keras`. The original run remains intact. If a destination already exists, review it and move it manually to a preserved backup before retrying; the importer never overwrites it. Preliminary runs remain inference-ineligible and are not imported into the product model registry.

The training manifest stays `REVIEW_REQUIRED` until the canonical data release process approves it. Do not bypass the training CLI's normal release gate to create an importable run.

## Technical references

- [`streamlit-webrtc` upstream README](https://github.com/whitphx/streamlit-webrtc) documents WebRTC frame callbacks, thread-safety, track cleanup, HTTPS requirements and ICE configuration.
- [Streamlit HTTPS support](https://docs.streamlit.io/develop/concepts/configuration/https-support) documents the certificate/key configuration used above.
- [Streamlit file uploader](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader) provides the upload widget used for image selection and drag-and-drop.
